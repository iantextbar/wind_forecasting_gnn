"""ERA5 wind at each node: ``u100`` and ``v100`` interpolated bilinearly (D-003).

Each usable group takes the 4 cells around its fixed centre (D-007, D-038) from the
first ERA5 grid that contains it. The components are interpolated, never the angle
or speed: averaging angles fails across north, and speed is not linear in u and v.
No bias correction: weather only builds edges (D-003, D-018).
"""

from __future__ import annotations

import logging

import polars as pl

from scripts.bronze.readers import Era5Grid
from scripts.bronze.specs import SOURCES
from scripts.silver.build import Built, Reader
from scripts.silver.config import SilverConfig
from scripts.silver.nodes import GROUP
from scripts.silver.time import TIME, Window, hour_grid

logger = logging.getLogger(__name__)

ERA5_TIME = "valid_time"
CELL_KEYS = ["latitude", "longitude"]


def node_cells(nodes: pl.DataFrame, node: str, grid: Era5Grid) -> pl.DataFrame:
    """The 4 grid cells around each node inside ``grid``, with their weights.

    Args:
        nodes: ``node``, ``latitude``, ``longitude`` (degrees).

    Returns:
        4 rows per node inside the grid (none for nodes outside): ``node``, cell
        ``latitude`` and ``longitude``, ``bilinear`` weight (sums to 1 per node)
        and ``nearest`` weight (1 on the closest cell, 0 elsewhere).
    """
    rows = []
    n_lat, n_lon = len(grid.latitudes), len(grid.longitudes)
    for name, lat, lon in nodes.select(node, *CELL_KEYS).iter_rows():
        if not (grid.south <= lat <= grid.north and grid.west <= lon <= grid.east):
            continue

        # Fractional position, in cells, from the north-west corner.
        y, x = (grid.north - lat) / grid.step, (lon - grid.west) / grid.step
        i, j = min(int(y), n_lat - 2), min(int(x), n_lon - 2)
        fy, fx = y - i, x - j
        near = (i + int(fy > 0.5), j + int(fx > 0.5))
        for di, wy in ((0, 1 - fy), (1, fy)):
            for dj, wx in ((0, 1 - fx), (1, fx)):
                rows.append(
                    {
                        node: name,
                        "latitude": float(grid.latitudes[i + di]),
                        "longitude": float(grid.longitudes[j + dj]),
                        "bilinear": wy * wx,
                        "nearest": float((i + di, j + dj) == near),
                    }
                )

    schema = {node: pl.String, **dict.fromkeys(CELL_KEYS, pl.Float64)}
    schema |= {"bilinear": pl.Float64, "nearest": pl.Float64}
    return pl.DataFrame(rows, schema=schema)


def weather_context(reader: Reader, config: SilverConfig) -> dict:
    """Bilinear weights per ERA5 source for every usable group, computed once.

    Returns ``{"groups": [G] frame, "weights": {source: frame}}``; a group outside
    every grid gets no weights and null wind (logged).
    """
    groups = (
        reader.silver("nodes", [GROUP, "usable", "latitude", "longitude"])
        .filter(pl.col("usable"))
        .drop("usable")
        .sort(GROUP)
        .collect()
    )
    remaining = groups.drop_nulls(CELL_KEYS)
    weights = {}
    for source in config.era5_sources:
        cells = node_cells(remaining, GROUP, SOURCES[source].reader.grid)
        weights[source] = cells.select(GROUP, *CELL_KEYS, "bilinear")
        remaining = remaining.filter(~pl.col(GROUP).is_in(cells[GROUP].implode()))

    if remaining.height or groups["latitude"].null_count():
        logger.warning(
            "node_weather_hour: %d usable groups outside every ERA5 grid or without "
            "a position; their wind is null",
            remaining.height + groups["latitude"].null_count(),
        )
    return {"groups": groups.select(GROUP), "weights": weights}


def build_node_weather_hour(
    window: Window, shared: dict, reader: Reader, config: SilverConfig
) -> Built:
    """``node_weather_hour`` for one month: ``u100``, ``v100`` (m/s, Float32) per
    usable group and hour; null where ERA5 has no value (e.g. past its last month).

    ``u`` is eastward and ``v`` northward wind at 100 m, instantaneous at ``time``.
    """
    u, v = config.era5_wind
    parts = []
    for source, weights in shared["weights"].items():
        if weights.is_empty():
            continue
        parts.append(
            reader.bronze(source, [ERA5_TIME, *CELL_KEYS, u, v])
            .filter(window.contains(ERA5_TIME))
            .join(weights.lazy(), on=CELL_KEYS)
            .group_by(GROUP, ERA5_TIME)
            .agg(
                (pl.col(u).cast(pl.Float64) * pl.col("bilinear")).sum().alias("u"),
                (pl.col(v).cast(pl.Float64) * pl.col("bilinear")).sum().alias("v"),
                pl.len().alias("cells"),
                pl.any_horizontal(pl.col(u).is_nan(), pl.col(v).is_nan())
                .any()
                .alias("nan"),
            )
            .collect(engine="streaming")
        )

    interpolated = (
        pl.concat(parts)
        .filter((pl.col("cells") == 4) & ~pl.col("nan"))
        .select(
            GROUP,
            pl.col(ERA5_TIME).cast(pl.Datetime("us", "UTC")).alias(TIME),
            pl.col("u").cast(pl.Float32).alias(u),
            pl.col("v").cast(pl.Float32).alias(v),
        )
    )
    frame = (
        shared["groups"]
        .join(pl.DataFrame(hour_grid(window)), how="cross")
        .join(interpolated, on=[GROUP, TIME], how="left")
    )

    counts = {
        "group_hours": frame.height,
        "group_hours_without_wind": frame[u].null_count(),
    }
    return Built(frame, counts)
