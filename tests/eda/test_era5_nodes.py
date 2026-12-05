from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from scripts.bronze.readers import Era5Grid
from scripts.eda.era5 import (
    agreement,
    angle_between,
    cell_series,
    direction_from,
    downwind_edges,
    masked_corr,
    node_cells,
    offset_correlation,
    weight_matrix,
    without_daily_cycle,
)
from scripts.utils.paths import DataPaths

GRID = Era5Grid(north=0, west=-40, south=-1, east=-39, step=0.5)


def test_bilinear_weights_reproduce_a_linear_field():
    nodes = pl.DataFrame(
        {"node": ["a", "out"], "latitude": [-0.6, 5.0], "longitude": [-39.9, -39.5]}
    )
    weights = node_cells(nodes, "node", GRID)
    cells, matrix = weight_matrix(weights, "node", ["a"], "bilinear")
    field = (2 * cells["latitude"] + 3 * cells["longitude"]).to_numpy()

    assert weights["node"].unique().to_list() == ["a"]
    assert field @ matrix == pytest.approx([2 * -0.6 + 3 * -39.9])
    nearest = weights.filter(pl.col("nearest") == 1)
    assert nearest.select("latitude", "longitude").row(0) == (-0.5, -40.0)


def test_node_on_the_grid_edge_is_inside():
    nodes = pl.DataFrame({"node": ["e"], "latitude": [-1.0], "longitude": [-39.0]})
    weights = node_cells(nodes, "node", GRID)

    assert weights["bilinear"].sum() == pytest.approx(1)
    assert weights.filter(pl.col("bilinear") == 1)["latitude"].item() == -1.0


def test_cell_series_keeps_utc_hours_and_cell_order(tmp_path):
    folder = tmp_path / "bronze" / "era5_toy"
    folder.mkdir(parents=True)
    start = datetime(2021, 10, 1, tzinfo=UTC)
    times = [start + timedelta(hours=h) for h in range(3) for _ in range(2)]
    pl.DataFrame(
        {
            "valid_time": times,
            "latitude": [-0.5, 0.0] * 3,
            "longitude": [-40.0] * 6,
            "u100": np.arange(6, dtype=np.float32),
        }
    ).write_parquet(folder / "part-00000.parquet")
    (folder / "_bronze_meta.json").write_text(
        '{"parts": [{"part": "part-00000.parquet", "rows": 6,'
        ' "time_start": "2021-10-01T00:00:00+00:00",'
        ' "time_end": "2021-10-01T02:00:00+00:00"}]}'
    )
    cells = pl.DataFrame({"latitude": [0.0, -0.5], "longitude": [-40.0, -40.0]})

    got_times, values = cell_series(
        DataPaths(tmp_path),
        "era5_toy",
        cells,
        ["u100"],
        datetime(2021, 10, 1, 1),
        datetime(2021, 10, 2),
    )

    assert got_times[0] == np.datetime64("2021-10-01T01:00")
    assert values["u100"].tolist() == [[3.0, 2.0], [5.0, 4.0]]


def test_directions_are_where_the_wind_comes_from():
    u = np.array([0.0, -1.0, 1.0])
    v = np.array([-1.0, 0.0, 0.0])

    assert direction_from(u, v).tolist() == [0.0, 90.0, 270.0]
    assert angle_between(np.array([350.0]), np.array([10.0])).tolist() == [20.0]


def test_agreement_and_masked_corr_use_only_shared_hours():
    reference = np.array([[1.0], [2.0], [3.0], [np.nan]])
    estimate = np.array([[2.0], [3.0], [4.0], [9.0]])
    row = agreement(reference, estimate).row(0, named=True)

    assert (row["pairs"], row["bias"], row["rmse"]) == (3, 1.0, 1.0)
    assert row["corr"] == pytest.approx(1)
    everywhere = np.ones(4, dtype=bool)
    assert masked_corr(reference[:, 0], estimate[:, 0], everywhere, 4)[1] == 3


def test_matrix_daily_cycle_removal_is_per_month_and_hour():
    x = np.array([[1.0], [3.0], [10.0], [np.nan]])
    month = np.array([1, 1, 1, 1])
    hour = np.array([0, 0, 1, 1])
    out = without_daily_cycle(x, month, hour)

    assert out[:3, 0].tolist() == [-1.0, 1.0, 0.0]
    assert np.isnan(out[3, 0])


def test_offset_correlation_finds_the_matching_half_hour():
    rng = np.random.default_rng(0)
    half = rng.normal(size=(200, 2))
    # Each hourly value is the half-hour just before it (offset -1).
    hourly = np.vstack([[np.nan, np.nan], half[1:-1:2]])
    scores = {k: offset_correlation(hourly, half, k)[0] for k in range(-2, 3)}

    assert max(scores, key=scores.get) == -1
    assert scores[-1] == pytest.approx(1)


def test_downwind_edges_follow_where_the_wind_blows_to():
    # Wind from the east (90°) blows west; from the south (180°) blows north.
    wind_from = np.array([90.0, 180.0, np.nan])
    bearings = np.array([270.0, 0.0, 300.0])  # targets west, north, west-north-west

    edges = downwind_edges(wind_from, bearings, half_angle_deg=45.0)

    assert edges.tolist() == [
        [True, False, True],
        [False, True, False],
        [False, False, False],
    ]
