"""Synthetic silver for gold: the silver tests' bronze, run through silver.

Three groups: ``A``/``B`` share a plant (the silver tests' leakage traps), ``C`` is
curtailed, ``D`` starts at hour 2, so ``exists`` is not constant.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import fields, replace

import polars as pl
from silver_synthetic import CONFIG, HOURS, FakeReader, Node, run_target_chain
from test_silver_target import leakage_network

from scripts.bronze.specs import SOURCES
from scripts.silver import weather
from scripts.silver.time import hour_grid, study_window
from scripts.utils.paths import DataPaths

LATE_START = 2

# By group order: a source due east of the first group, and one to the south.
POSITIONS = ((-5.0, -36.0), (-5.0, -35.0), (-7.0, -36.0))
PREVAILING = (90.0, None, 135.0)


def network() -> list[Node]:
    late = HOURS - LATE_START
    return [
        *leakage_network(),
        Node(
            "C",
            [20.0 + h for h in range(HOURS)],
            [80.0] * HOURS,
            limit=[None, 15.0] + [None] * (HOURS - 2),
        ),
        Node("D", [5.0 + h for h in range(late)], [40.0] * late, offset=LATE_START),
    ]


def truncated(nodes: Sequence[Node], cut: int) -> list[Node]:
    """``nodes`` without anything from hour ``cut`` on, in every series."""
    result = []
    for node in nodes:
        series = {
            f.name: getattr(node, f.name)[: cut - node.offset]
            for f in fields(node)
            if isinstance(getattr(node, f.name), list)
        }
        result.append(replace(node, **series))

    return result


def era5_bronze(nodes: pl.DataFrame, hours: int) -> dict[str, pl.DataFrame]:
    """ERA5 cells around ``nodes`` for the first ``hours`` hours, changing each hour."""
    times = hour_grid(study_window(CONFIG)).head(hours)
    stamps = pl.DataFrame(
        {"valid_time": times.cast(pl.Datetime("ns", "UTC")), "hour": range(hours)}
    )
    frames = {}
    for source in CONFIG.era5_sources:
        grid = SOURCES[source].reader.grid
        cells = pl.DataFrame({"latitude": grid.latitudes}).join(
            pl.DataFrame({"longitude": grid.longitudes}), how="cross"
        )
        near = cells.filter(
            pl.any_horizontal(
                ((pl.col("latitude") - lat).abs() < 1)
                & ((pl.col("longitude") - lon).abs() < 1)
                for lat, lon in nodes.select("latitude", "longitude").iter_rows()
            )
        )
        frames[source] = near.join(stamps, how="cross").select(
            "latitude",
            "longitude",
            "valid_time",
            (pl.col("hour") - 8).cast(pl.Float32).alias("u100"),
            pl.col("latitude").cast(pl.Float32).alias("v100"),
        )

    return frames


def silver_reader(hours: int = HOURS) -> FakeReader:
    """Silver ``nodes``, ``node_hour`` and ``node_weather_hour`` from data up to
    hour ``hours`` (exclusive), on the grid of the whole study period.
    """
    reader = run_target_chain(truncated(network(), hours))
    groups = reader.silver_frames["nodes"].sort("stable_group")
    assert groups.height == len(POSITIONS)
    reader.silver_frames["nodes"] = groups.with_columns(
        region=pl.lit("Nordeste"),
        state=pl.lit("RN"),
        latitude=pl.Series([p[0] for p in POSITIONS]),
        longitude=pl.Series([p[1] for p in POSITIONS]),
        position_source=pl.lit("sigel_turbines"),
        prevailing_from_deg=pl.Series(PREVAILING, dtype=pl.Float64),
    )

    reader.bronze_frames.update(era5_bronze(reader.silver_frames["nodes"], hours))
    shared = weather.weather_context(reader, CONFIG)
    reader.silver_frames["node_weather_hour"] = weather.build_node_weather_hour(
        study_window(CONFIG), shared, reader, CONFIG
    ).frame.sort("stable_group", "time")

    return reader


def write_silver(paths: DataPaths, reader: FakeReader) -> None:
    """The tables gold reads, on disk with the metadata it follows."""
    bronze_input = {
        "fingerprint": "bronze-1",
        "raw_modified_utc": ["2026-11-20T00:00:00+00:00"] * 2,
    }
    source = paths.bronze / "src"
    source.mkdir(parents=True, exist_ok=True)
    (source / "_bronze_meta.json").write_text(json.dumps(bronze_input))

    for name in ("nodes", "node_hour", "node_weather_hour"):
        directory = paths.silver / name
        directory.mkdir(parents=True, exist_ok=True)
        reader.silver_frames[name].write_parquet(directory / "part-00000.parquet")
        meta = {"fingerprint": f"{name}-1", "inputs": {"bronze/src": bronze_input}}
        (directory / "_silver_meta.json").write_text(json.dumps(meta))
