"""Silver long tables to ``[T, N]`` arrays, and no leakage from bronze to gold."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import polars as pl
import pytest
from gold_synthetic import LATE_START, silver_reader
from silver_synthetic import CONFIG, HOURS, FakeReader

from scripts.gold.build import time_axis, write_gold
from scripts.gold.channels import CHANNELS, published_by_now
from scripts.gold.hourly import GoldBuildError, hourly_array
from scripts.gold.static import node_table
from scripts.gold.store import GoldStore

SPEC = {spec.key: spec for spec in CHANNELS}


def build(reader, key: str) -> np.ndarray:
    return hourly_array(SPEC[key], reader, time_axis(CONFIG), node_table(reader))


def silver_column(reader, key: str) -> np.ndarray:
    """``[T, N]`` of the channel's silver column, by pivot: null as NaN."""
    spec = SPEC[key]
    wide = (
        reader.silver_frames[spec.table]
        .pivot("stable_group", index="time", values=spec.column)
        .sort("time")
    )
    groups = node_table(reader)["stable_group"]

    return wide.select(groups.to_list()).cast(pl.Float32).to_numpy()


def test_the_registry_holds_the_twelve_channels():
    assert sorted(SPEC) == [
        "inputs/capacity_factor",
        "inputs/capacity_mw",
        "inputs/exists",
        "inputs/limited_share",
        "inputs/limited_share_cnf",
        "inputs/limited_share_ene",
        "inputs/limited_share_rel",
        "inputs/share_present",
        "targets/measured",
        "targets/training",
        "weather/u100",
        "weather/v100",
    ]
    assert len(CHANNELS) == len(SPEC)


@pytest.mark.parametrize("key", [k for k in SPEC if k != "inputs/exists"])
def test_every_value_is_silvers_at_its_hour_and_group(reader, key):
    array = build(reader, key)
    expected = silver_column(reader, key)
    if SPEC[key].null_value is not None:
        expected = np.nan_to_num(expected, nan=SPEC[key].null_value)

    assert array.dtype == np.float32
    assert array.shape == (HOURS, 3)
    np.testing.assert_array_equal(array, expected)


def test_missing_values_stay_nan_and_shares_become_zero(reader):
    capacity_factor = build(reader, "inputs/capacity_factor")
    share = build(reader, "inputs/share_present")

    assert np.isnan(capacity_factor).any()
    assert not np.isnan(share).any()
    np.testing.assert_array_equal(share == 0, np.isnan(capacity_factor))


def test_exists_starts_at_the_first_published_row_and_stays(reader):
    exists = build(reader, "inputs/exists")
    late = [k for k in range(exists.shape[1]) if not exists[0, k]]

    assert exists.dtype == bool
    assert len(late) == 1
    np.testing.assert_array_equal(exists[:, late[0]], np.arange(HOURS) >= LATE_START)
    assert exists.sum() == 3 * HOURS - LATE_START


def test_a_silent_group_still_exists():
    published = np.array([[0, 2], [1, 0], [0, 0]], dtype=np.float32)

    np.testing.assert_array_equal(
        published_by_now(published), [[False, True], [True, True], [True, True]]
    )


def test_a_month_boundary_splits_the_read_not_the_array(reader):
    """The synthetic hours cross no month, so relabel them to start on one's edge."""
    shift = pl.duration(days=30, hours=15)
    moved = FakeReader(
        {},
        reader.silver_frames
        | {
            "node_hour": reader.silver_frames["node_hour"].with_columns(
                pl.col("time") + shift
            )
        },
    )
    time = time_axis(CONFIG) + np.timedelta64(30 * 24 + 15, "h")
    spec = SPEC["inputs/capacity_factor"]

    assert len(set(time.astype("datetime64[M]"))) == 2
    np.testing.assert_array_equal(
        hourly_array(spec, moved, time, node_table(reader)),
        build(reader, spec.key),
    )


@pytest.mark.parametrize(
    "broken",
    [
        lambda f: f.reverse(),
        lambda f: f.sample(fraction=1.0, shuffle=True, seed=0),
        lambda f: f.sort("time", "stable_group"),  # every row there, wrong order
        lambda f: f.slice(1),  # incomplete
        lambda f: pl.concat([f, f.tail(1)]),  # repeated
        lambda f: f.with_columns(stable_group=pl.col("stable_group") + "x"),
    ],
)
def test_a_shuffled_or_incomplete_part_raises(reader, broken):
    frames = reader.silver_frames
    bad = FakeReader({}, frames | {"node_hour": broken(frames["node_hour"])})

    with pytest.raises(GoldBuildError, match="not exactly one per"):
        hourly_array(
            SPEC["targets/measured"], bad, time_axis(CONFIG), node_table(reader)
        )


def test_another_axis_is_refused(reader):
    spec = replace(SPEC["weather/u100"], axes=("time", "cell"))

    with pytest.raises(GoldBuildError, match="axes"):
        hourly_array(spec, reader, time_axis(CONFIG), node_table(reader))


# --- No leakage, from bronze to gold (CLAUDE.md, S2) ------------------------------


@pytest.mark.parametrize("cut", range(LATE_START + 1, HOURS))
def test_inputs_and_weather_do_not_change_when_later_data_is_removed(
    store, tmp_path, cut
):
    write_gold(tmp_path / "cut", silver_reader(hours=cut), CONFIG)
    shorter = GoldStore.open(tmp_path / "cut")

    np.testing.assert_array_equal(shorter.time, store.time)
    for role in ("inputs", "weather"):
        for name in store.names(role):
            key = f"{role}/{name}"
            np.testing.assert_array_equal(
                shorter.array(key)[:cut],
                store.array(key)[:cut],
                err_msg=f"{key} changes when data after hour {cut} is removed",
            )
    # The removal did take data away, so the comparison above is not vacuous.
    assert np.isnan(shorter.array("inputs/capacity_factor")[cut:]).all()
    assert np.isnan(shorter.array("weather/u100")[cut:]).all()
