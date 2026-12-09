"""The silver harness: contracts, skipping, metadata, build order."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pandera.polars as pa
import polars as pl
import pytest
from pandera.engines.polars_engine import DateTime
from silver_synthetic import CONFIG

from scripts.silver.build import (
    META_FILENAME,
    Built,
    LayerReader,
    PartedBuild,
    SilverBuildError,
    SilverTable,
    WholeBuild,
    build_order,
    build_table,
    check_frame,
)
from scripts.silver.time import HOUR, TIME, Window, hour_grid, study_window
from scripts.utils.paths import DataPaths


class Toy(pa.DataFrameModel):
    entity: pl.String
    time: DateTime = pa.Field(dtype_kwargs={"time_zone": "UTC", "time_unit": "us"})
    value: pl.Float64 = pa.Field(nullable=True, ge=0)

    class Config:
        strict = True


WINDOW = study_window(CONFIG)


def grid_frame(window: Window = WINDOW, entities=("a", "b")) -> pl.DataFrame:
    hours = hour_grid(window)
    return (
        pl.DataFrame({"entity": list(entities)})
        .join(pl.DataFrame(hours), how="cross")
        .with_columns(value=pl.lit(1.0))
    )


def toy_table(build=None, grid: bool = True, inputs=("bronze/src",)) -> SilverTable:
    return SilverTable(
        name="toy",
        inputs=inputs,
        schema=Toy,
        keys=("entity", TIME),
        build=build or WholeBuild(lambda reader, config: Built(grid_frame(), {"n": 1})),
        grid_entity="entity" if grid else None,
    )


def test_check_frame_accepts_and_sorts_a_complete_grid():
    frame = grid_frame().reverse()
    checked = check_frame(toy_table(), frame, WINDOW)

    assert checked.equals(frame.sort("entity", TIME))


@pytest.mark.parametrize(
    "broken",
    [
        lambda f: f.with_columns(value=pl.lit(-1.0)),  # out of range
        lambda f: f.with_columns(value=pl.lit(float("nan"))),  # NaN, not null
        lambda f: f.with_columns(extra=pl.lit(1)),  # undeclared column
        lambda f: pl.concat([f, f.head(1)]),  # repeated key
        lambda f: f.slice(1),  # an hour missing
        lambda f: f.with_columns(pl.col(TIME).dt.replace_time_zone(None)),  # naive
    ],
)
def test_check_frame_rejects_broken_parts(broken):
    with pytest.raises(SilverBuildError):
        check_frame(toy_table(), broken(grid_frame()), WINDOW)


def test_nan_check_names_the_column():
    frame = grid_frame().with_columns(value=pl.lit(float("nan")))
    with pytest.raises(SilverBuildError, match="value"):
        check_frame(toy_table(grid=False), frame, WINDOW)


def make_paths(tmp_path) -> DataPaths:
    paths = DataPaths(tmp_path)
    source = paths.bronze / "src"
    source.mkdir(parents=True)
    meta = {
        "fingerprint": "bronze-1",
        "built_at_utc": "2026-12-01T00:00:00+00:00",
        "parts": [{"raw_modified_utc": "2026-11-20T00:00:00+00:00"}],
    }
    (source / "_bronze_meta.json").write_text(json.dumps(meta))
    return paths


def test_build_writes_metadata_and_skips_when_unchanged(tmp_path):
    paths = make_paths(tmp_path)
    reader = LayerReader(paths)

    first = build_table(toy_table(), paths, CONFIG, reader)
    second = build_table(toy_table(), paths, CONFIG, reader)
    changed = build_table(
        toy_table(), paths, replace(CONFIG, stuck_min_hours=4), reader
    )

    assert (first.status, second.status, changed.status) == (
        "built",
        "skipped",
        "built",
    )
    meta = json.loads((paths.silver / "toy" / META_FILENAME).read_text())
    assert meta["rows"] == grid_frame().height
    assert meta["counts"] == {"n": 1}
    assert (
        meta["inputs"]["bronze/src"]["raw_modified_utc"]
        == ["2026-11-20T00:00:00+00:00"] * 2
    )
    assert meta["config"]["stuck_min_hours"] == 4
    assert pl.read_parquet(paths.silver / "toy" / "*.parquet").height == meta["rows"]


def test_a_rebuild_with_new_input_fingerprint_is_not_skipped(tmp_path):
    paths = make_paths(tmp_path)
    reader = LayerReader(paths)
    build_table(toy_table(), paths, CONFIG, reader)

    meta_file = paths.bronze / "src" / "_bronze_meta.json"
    meta = json.loads(meta_file.read_text()) | {"fingerprint": "bronze-2"}
    meta_file.write_text(json.dumps(meta))

    assert build_table(toy_table(), paths, CONFIG, reader).status == "built"


def test_a_failed_build_leaves_the_previous_output(tmp_path):
    paths = make_paths(tmp_path)
    reader = LayerReader(paths)
    build_table(toy_table(), paths, CONFIG, reader)

    broken = WholeBuild(lambda reader, config: Built(grid_frame().slice(1)))
    with pytest.raises(SilverBuildError):
        build_table(toy_table(broken), paths, CONFIG, reader, force=True)

    assert (
        pl.read_parquet(paths.silver / "toy" / "*.parquet").height
        == grid_frame().height
    )
    assert not list(paths.silver.glob(".toy*"))


def test_parted_build_writes_one_part_per_month(tmp_path):
    paths = make_paths(tmp_path)
    config = replace(
        CONFIG,
        study_start_local=datetime(2023, 1, 30),
        study_end_local=datetime(2023, 2, 2),
    )
    build = PartedBuild(lambda window, shared, reader, cfg: Built(grid_frame(window)))

    report = build_table(toy_table(build), paths, config, LayerReader(paths))

    meta = json.loads((paths.silver / "toy" / META_FILENAME).read_text())
    assert report.parts == 2  # January and February (UTC)
    assert [p["time_end"] for p in meta["parts"]][0] < "2023-02-01T00:00:00"
    hours = (study_window(config).end - study_window(config).start) // HOUR
    assert report.rows == 2 * hours


def test_missing_input_fails_before_building(tmp_path):
    paths = make_paths(tmp_path)
    table = toy_table(inputs=("bronze/src", "silver/absent"))
    with pytest.raises(SilverBuildError, match="silver/absent"):
        build_table(table, paths, CONFIG, LayerReader(paths))


def test_build_order_puts_inputs_first():
    a = replace(toy_table(), name="a", inputs=())
    b = replace(toy_table(), name="b", inputs=("silver/a",))
    c = replace(toy_table(), name="c", inputs=("silver/b", "silver/a"))
    tables = {"c": c, "b": b, "a": a}

    assert build_order(tables, ["c", "b", "a"]) == ["a", "b", "c"]
    assert build_order(tables, ["c"]) == ["c"]  # unselected inputs are read as is


def test_build_order_rejects_unknown_silver_inputs():
    bad = replace(toy_table(), name="x", inputs=("silver/nope",))
    with pytest.raises(ValueError, match="nope"):
        build_order({"x": bad}, ["x"])


def test_window_time_ranges_are_utc():
    assert WINDOW.start.tzinfo == UTC
    assert WINDOW.end - WINDOW.start == timedelta(hours=12)
