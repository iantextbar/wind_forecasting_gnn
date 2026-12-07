"""ERA5 wind at the nodes: bilinear u/v on the real grids (D-003)."""

from __future__ import annotations

import polars as pl
import pytest
from silver_synthetic import CONFIG, FakeReader

from scripts.bronze.specs import SOURCES
from scripts.silver import weather
from scripts.silver.time import hour_grid, study_window

NODES = pl.DataFrame(
    {
        "stable_group": ["A", "S", "X"],
        "usable": [True, True, False],
        "latitude": [-5.1, -30.33, -5.1],  # A in the northeast grid, S in the South
        "longitude": [-36.1, -51.07, -36.1],
    }
)


def era5_frame(source: str, hours: pl.Series) -> pl.DataFrame:
    """Every cell of ``source`` near the nodes, with u = 10 + longitude, v = latitude.

    A linear field: bilinear interpolation must return it exactly at any point.
    """
    grid = SOURCES[source].reader.grid
    cells = pl.DataFrame({"latitude": grid.latitudes}).join(
        pl.DataFrame({"longitude": grid.longitudes}), how="cross"
    )
    near = cells.filter(
        pl.any_horizontal(
            ((pl.col("latitude") - lat).abs() < 1)
            & ((pl.col("longitude") - lon).abs() < 1)
            for lat, lon in NODES.select("latitude", "longitude").iter_rows()
        )
    )
    return near.join(
        pl.DataFrame({"valid_time": hours.cast(pl.Datetime("ns", "UTC"))}), how="cross"
    ).with_columns(
        (10 + pl.col("longitude")).cast(pl.Float32).alias("u100"),
        pl.col("latitude").cast(pl.Float32).alias("v100"),
    )


def test_bilinear_wind_is_exact_for_a_linear_field_and_null_where_era5_ends():
    window = study_window(CONFIG)
    hours = hour_grid(window)
    available = hours.head(hours.len() - 2)  # ERA5 ends two hours early
    reader = FakeReader(
        {s: era5_frame(s, available) for s in CONFIG.era5_sources},
        {"nodes": NODES},
    )

    shared = weather.weather_context(reader, CONFIG)
    built = weather.build_node_weather_hour(window, shared, reader, CONFIG)
    frame = built.frame.sort("stable_group", "time")

    assert frame["stable_group"].unique().sort().to_list() == ["A", "S"]  # usable
    assert frame.height == 2 * hours.len()
    a = frame.filter(pl.col("stable_group") == "A").drop_nulls()
    s = frame.filter(pl.col("stable_group") == "S").drop_nulls()
    assert a["u100"].to_list() == pytest.approx([10 - 36.1] * a.height, abs=1e-4)
    assert a["v100"].to_list() == pytest.approx([-5.1] * a.height, abs=1e-4)
    assert s["u100"].to_list() == pytest.approx([10 - 51.07] * s.height, abs=1e-4)
    assert built.counts["group_hours_without_wind"] == 2 * 2


def test_each_group_takes_cells_from_one_grid_only():
    reader = FakeReader({}, {"nodes": NODES})
    shared = weather.weather_context(reader, CONFIG)

    groups = [set(w["stable_group"]) for w in shared["weights"].values()]
    assert set.union(*groups) == {"A", "S"}
    assert not set.intersection(*groups)
    for frame in shared["weights"].values():
        sums = frame.group_by("stable_group").agg(pl.col("bilinear").sum())
        assert sums["bilinear"].to_list() == pytest.approx([1.0] * sums.height)
