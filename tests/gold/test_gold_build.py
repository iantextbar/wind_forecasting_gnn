"""The gold build end to end: skipping, reproducibility, checks and the swap."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import polars as pl
import pytest
from silver_synthetic import CONFIG

from scripts.gold.build import build_gold, split_ranges, time_axis, write_gold
from scripts.gold.channels import CHANNELS
from scripts.gold.checks import (
    check_faithful,
    gold_persistence,
    silver_persistence,
)
from scripts.gold.hourly import GoldBuildError
from scripts.gold.store import GoldStore
from scripts.silver.config import SilverConfig
from scripts.silver.splits import SPLIT_NAMES, split_of
from scripts.silver.time import TIME


def test_the_study_axis_and_splits_have_the_decided_lengths():
    time = time_axis(SilverConfig())
    ranges = split_ranges(time)

    assert len(time) == 44_568
    assert time[0] == np.datetime64("2021-10-01T04:00:00")
    assert time[-1] == np.datetime64("2026-11-01T03:00:00")
    assert tuple(ranges) == SPLIT_NAMES
    assert [r.stop - r.start for r in ranges.values()] == [27_048, 8_760, 8_760]

    # Index ranges and the expression the layers above silver use must agree.
    labels = pl.DataFrame(
        {TIME: pl.Series(time.astype("datetime64[us]")).dt.replace_time_zone("UTC")}
    ).select(split_of())["split"]
    for name, part in ranges.items():
        assert (labels[part] == name).all()


def test_build_records_its_provenance_and_skips_when_unchanged(paths):
    first = build_gold(paths, CONFIG)
    second = build_gold(paths, CONFIG)

    assert (first.status, second.status) == ("built", "skipped")
    assert second.content_hash == first.content_hash
    store = GoldStore.open(paths.gold)
    store.verify()
    provenance = store.metadata["provenance"]
    assert provenance["silver"] == {
        "node_hour": "node_hour-1",
        "node_weather_hour": "node_weather_hour-1",
        "nodes": "nodes-1",
    }
    assert (
        provenance["raw_modified_utc"]["bronze/src"]
        == ["2026-11-20T00:00:00+00:00"] * 2
    )
    assert store.names("inputs") == [s.name for s in CHANNELS if s.role == "inputs"]


def test_two_forced_builds_give_the_same_content_hash(paths):
    first = build_gold(paths, CONFIG, force=True)
    second = build_gold(paths, CONFIG, force=True)

    assert (first.status, second.status) == ("built", "built")
    assert first.content_hash == second.content_hash


def test_a_new_silver_fingerprint_or_registry_rebuilds(paths):
    build_gold(paths, CONFIG)
    fewer = tuple(s for s in CHANNELS if s.name != "limited_share_rel")
    assert build_gold(paths, CONFIG, fewer).status == "built"
    assert build_gold(paths, CONFIG, fewer).status == "skipped"

    meta_file = paths.silver / "node_hour" / "_silver_meta.json"
    meta = json.loads(meta_file.read_text()) | {"fingerprint": "node_hour-2"}
    meta_file.write_text(json.dumps(meta))
    assert build_gold(paths, CONFIG, fewer).status == "built"


def test_a_failed_check_leaves_the_previous_gold(paths):
    first = build_gold(paths, CONFIG)

    part = paths.silver / "node_hour" / "part-00000.parquet"
    pl.read_parquet(part).with_columns(share_present=pl.lit(0.0)).write_parquet(part)
    with pytest.raises(GoldBuildError, match="share_present is 0"):
        build_gold(paths, CONFIG, force=True)

    assert GoldStore.open(paths.gold).content_hash == first.content_hash
    GoldStore.open(paths.gold).verify()
    assert not list(paths.root.glob(".gold*"))


@pytest.mark.parametrize("damage", ["delete", "alter"])
def test_damaged_gold_is_rebuilt_instead_of_skipped(paths, damage):
    first = build_gold(paths, CONFIG)
    array = paths.gold / "inputs" / "capacity_factor.npy"
    if damage == "delete":
        array.unlink()
    else:
        array.write_bytes(array.read_bytes()[:-1])

    second = build_gold(paths, CONFIG)

    assert (second.status, second.content_hash) == ("built", first.content_hash)
    GoldStore.open(paths.gold).verify()


def test_silver_built_from_an_older_input_is_refused(paths):
    upstream = paths.silver / "upstream"
    upstream.mkdir()
    (upstream / "_silver_meta.json").write_text(
        json.dumps({"fingerprint": "upstream-2", "inputs": {}})
    )
    meta_file = paths.silver / "node_hour" / "_silver_meta.json"
    meta = json.loads(meta_file.read_text())
    meta["inputs"]["silver/upstream"] = {"fingerprint": "upstream-1"}
    meta_file.write_text(json.dumps(meta))

    with pytest.raises(GoldBuildError, match="older 'silver/upstream'"):
        build_gold(paths, CONFIG)
    assert not paths.gold.exists()


def test_bronze_rebuilt_after_silver_is_refused(paths):
    build_gold(paths, CONFIG)
    meta_file = paths.bronze / "src" / "_bronze_meta.json"
    meta = json.loads(meta_file.read_text()) | {"fingerprint": "bronze-2"}
    meta_file.write_text(json.dumps(meta))

    # Not "up to date": silver still holds the old bronze's values.
    with pytest.raises(GoldBuildError, match="older 'bronze/src'"):
        build_gold(paths, CONFIG)


def test_missing_silver_fails_before_building(paths):
    (paths.silver / "nodes" / "_silver_meta.json").unlink()

    with pytest.raises(GoldBuildError, match="nodes"):
        build_gold(paths, CONFIG)
    assert not paths.gold.exists()


@pytest.mark.parametrize(
    "change",
    [
        lambda s: replace(s, column="target_capacity_factor_train"),
        lambda s: replace(s, null_value=0.0),
    ],
)
def test_the_faithful_check_catches_values_that_differ(reader, store, change):
    measured = next(s for s in CHANNELS if s.key == "targets/measured")

    with pytest.raises(GoldBuildError, match="differ from silver"):
        check_faithful(store, reader, CONFIG, [change(measured)])


def test_persistence_through_gold_matches_silver(reader, tmp_path):
    write_gold(tmp_path / "gold", reader, CONFIG)
    store = GoldStore.open(tmp_path / "gold")
    horizons = (1, 3, 12)

    found = gold_persistence(store, "train", horizons)
    expected = silver_persistence(reader, "train", horizons)

    assert [n for _, n, _ in found] == [n for _, n, _ in expected]
    assert found[0][1] > 0 and found[-1][1] == 0
    np.testing.assert_allclose(
        [r for *_, r in found], [r for *_, r in expected], atol=1e-6
    )
