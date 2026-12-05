import json
from collections import Counter
from datetime import datetime, timedelta

import polars as pl

from scripts.bronze.specs import SourceSpec
from scripts.eda.bronze import BRONZE_META_FILE
from scripts.eda.profile import (
    MAX_TRACKED_VALUES,
    ColumnStats,
    Grid,
    GridAccumulator,
    ProfileConfig,
    duplicate_report,
    gap_class,
    profile_source,
    summary_row,
)
from scripts.utils.paths import DataPaths

HOUR = timedelta(hours=1)


def _hours(*hours: int) -> list[datetime]:
    return [datetime(2023, 1, 1) + timedelta(hours=h) for h in hours]


def test_gap_class_edges_are_inclusive():
    assert gap_class(timedelta(hours=1)) == "<= 1 h"
    assert gap_class(timedelta(hours=2)) == "<= 3 h"
    assert gap_class(timedelta(hours=168)) == "<= 168 h"
    assert gap_class(timedelta(hours=169)) == "> 168 h"


def test_grid_counts_gaps_inside_parts_and_across_part_boundaries():
    grid = GridAccumulator(HOUR)
    # Part 1: hours 0, 1, 3 (hour 2 missing). Part 2: hours 6, 7 (4 and 5 missing,
    # a gap straddling the two parts).
    grid.add_part(pl.DataFrame({"id": ["a"] * 3, "_t": _hours(0, 1, 3)}), "id")
    grid.add_part(pl.DataFrame({"id": ["a"] * 2, "_t": _hours(6, 7)}), "id")

    span = grid.spans["a"]
    assert span.present == 5
    assert span.missing == 3 * HOUR
    assert span.longest_gap == 2 * HOUR
    assert grid.gap_counts == Counter({"<= 1 h": 1, "<= 3 h": 1})
    assert grid.gap_missing == Counter({"<= 1 h": 1, "<= 3 h": 2})


def test_grid_does_not_count_absence_before_an_entity_starts():
    grid = GridAccumulator(HOUR)
    grid.add_part(pl.DataFrame({"id": ["a", "a"], "_t": _hours(0, 1)}), "id")
    grid.add_part(pl.DataFrame({"id": ["b", "b"], "_t": _hours(50, 51)}), "id")

    assert grid.spans["b"].missing == timedelta(0)
    assert sum(grid.gap_counts.values()) == 0


def test_column_stats_stop_tracking_values_beyond_the_limit():
    stats = ColumnStats("Int64")
    counts = pl.DataFrame({"v": range(MAX_TRACKED_VALUES + 1), "len": [1] * 1001})

    stats.add_values(counts, "v")

    assert stats.overflow
    assert stats.distinct == f">{MAX_TRACKED_VALUES + 1}"


def test_duplicate_report_separates_copies_from_conflicts():
    lf = pl.LazyFrame(
        {
            "id": ["a", "a", "b", "b", "c"],
            "t": _hours(0, 0, 0, 0, 0),
            "group": ["g1", "g1", "g1", "g2", "g1"],
            "v": [1.0, 1.0, 2.0, 2.0, 3.0],
        }
    )

    report = duplicate_report(lf, ["id", "t"], "t")

    assert report["rows_beyond_first"] == 2
    assert report["exact_copy_rows"] == 1
    assert report["keys_with_conflicting_values"] == 1
    assert report["keys_differing_by_column"] == {"group": 1}


def _write_part(folder, index: int, frame: pl.DataFrame) -> dict:
    name = f"part-{index:05d}.parquet"
    frame.write_parquet(folder / name)
    return {"part": name, "rows": frame.height, "duplicate_key_rows": 0}


def test_profile_source_merges_parts_and_applies_the_row_filter(tmp_path):
    paths = DataPaths(tmp_path)
    folder = paths.bronze / "gen"
    folder.mkdir(parents=True)
    # Two parts split January; "s" rows are a non-wind type the filter drops.
    part1 = pl.DataFrame(
        {
            "id": ["a", "a", "s"],
            "kind": ["wind", "wind", "solar"],
            "t": _hours(0, 1, 0),
            "v": [0.0, None, 5.0],
        }
    )
    part2 = pl.DataFrame(
        {
            "id": ["a", "b"],
            "kind": ["wind", "wind"],
            "t": _hours(3, 3),
            "v": [-1.0, 4.0],
        }
    )
    parts = [_write_part(folder, 0, part1), _write_part(folder, 1, part2)]
    meta = {"fingerprint": "f", "rows": 5, "duplicate_key_rows": 0, "parts": parts}
    (folder / BRONZE_META_FILE).write_text(json.dumps(meta))
    spec = SourceSpec(
        name="gen",
        patterns=("*.parquet",),
        schema={
            "id": pl.String,
            "kind": pl.String,
            "t": pl.Datetime("us"),
            "v": pl.Float64,
        },
        sort_keys=("t", "id"),
        unique_keys=("id", "t"),
        time_column="t",
    )
    config = ProfileConfig(
        row_filter=pl.col("kind") == "wind",
        row_filter_label="wind",
        entity="id",
        grid=Grid(HOUR, pl.col("t")),
    )

    profile = profile_source(paths, spec, config)

    assert profile.rows_profiled == 4
    v = profile.columns["v"]
    assert (v.nulls, v.zeros, v.negatives) == (1, 1, 1)
    assert (v.minimum, v.maximum) == (-1.0, 4.0)
    assert profile.columns["kind"].values == Counter({"wind": 4})
    assert profile.monthly["entities"].to_list() == [2]
    assert profile.grid.spans["a"].missing == HOUR
    assert summary_row(profile)["entities_with_gaps"] == 1
