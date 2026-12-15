"""The gold format: exact round trip, integrity checks and named axes."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys

import numpy as np
import polars as pl
import pytest

from scripts.gold.store import (
    META_FILENAME,
    GoldFormatError,
    GoldStore,
    GoldWriter,
)

T, N, CELLS = 6, 3, 4
TIME = np.datetime64("2023-01-01T00", "s") + np.arange(T) * np.timedelta64(3600, "s")
NODES = pl.DataFrame(
    {"stable_group": ["a", "b", "c"], "prevailing_from_deg": [90.0, None, 135.0]}
)
SPLITS = {"train": slice(0, 3), "validation": slice(3, 5), "test": slice(5, T)}


def arrays() -> dict[str, np.ndarray]:
    hourly = np.arange(T * N, dtype=np.float32).reshape(T, N) / 7
    hourly[1, 2] = hourly[4, 0] = np.nan

    return {
        "inputs/capacity_factor": hourly,
        "inputs/exists": hourly > 0.5,
        "static/distance_km": np.arange(N * N, dtype=np.float32).reshape(N, N),
    }


AXES = {
    "inputs/capacity_factor": ("time", "node"),
    "inputs/exists": ("time", "node"),
    "static/distance_km": ("node", "node"),
}


def write(root, data=None, provenance=None, nodes=NODES, splits=SPLITS) -> str:
    writer = GoldWriter(root)
    writer.add_axis("time", TIME)
    writer.add_axis("node", nodes)
    for key, array in (data or arrays()).items():
        writer.add_array(key, array, axes=AXES[key], unit="-", description=key)

    return writer.finish(splits=splits, provenance=provenance)


@pytest.mark.parametrize("mmap", [True, False])
def test_round_trip_is_exact_and_read_only(tmp_path, mmap):
    content_hash = write(tmp_path / "gold")
    store = GoldStore.open(tmp_path / "gold", mmap=mmap)
    store.verify()

    assert store.content_hash == content_hash
    assert store.nodes.equals(NODES)
    np.testing.assert_array_equal(store.time, TIME)
    assert store.split("validation") == slice(3, 5)
    assert store.names("inputs") == ["capacity_factor", "exists"]
    assert store.info("inputs/capacity_factor")["missing"] == 2
    for key, expected in arrays().items():
        found = store.array(key)
        assert found.dtype == expected.dtype
        np.testing.assert_array_equal(found, expected)  # NaN positions included
        with pytest.raises(ValueError, match="read-only"):
            found[0, 0] = 0


def test_content_hash_follows_the_data_only(tmp_path):
    first = write(tmp_path / "a", provenance={"git_commit": "1"})
    same = write(tmp_path / "b", provenance={"git_commit": "2"})

    data = arrays()
    data["inputs/capacity_factor"][0, 0] += 1
    other_value = write(tmp_path / "c", data)
    other_nodes = write(
        tmp_path / "d", nodes=NODES.with_columns(stable_group=pl.lit("z"))
    )
    moved_boundary = SPLITS | {"train": slice(0, 2), "validation": slice(2, 5)}
    other_splits = write(tmp_path / "e", splits=moved_boundary)

    assert first == same
    assert len({first, other_value, other_nodes, other_splits}) == 4


def test_numpy_split_bounds_are_stored_as_integers(tmp_path):
    bounds = np.array([0, 3, 5, T])
    splits = {
        name: slice(bounds[k], bounds[k + 1])
        for k, name in enumerate(("train", "validation", "test"))
    }
    write(tmp_path / "gold", splits=splits)

    assert GoldStore.open(tmp_path / "gold").split("test") == slice(5, T)


@pytest.mark.parametrize(
    ("splits", "message"),
    [
        (SPLITS | {"validation": slice(2, 5)}, "overlap"),
        ({"validation": slice(3, 5), "train": slice(0, 3)}, "time order"),
        (SPLITS | {"test": slice(5, T + 1)}, "outside"),
        (SPLITS | {"test": slice(5, None)}, "integer bounds"),
        (SPLITS | {"train": slice(None, 3)}, "integer bounds"),
        (SPLITS | {"train": slice(0, 3, 1)}, "integer bounds"),
    ],
)
def test_writer_refuses_bad_splits(tmp_path, splits, message):
    with pytest.raises(GoldFormatError, match=message):
        write(tmp_path / "gold", splits=splits)


def test_verify_passes_on_a_copy_and_catches_damage(tmp_path):
    write(tmp_path / "gold")
    copy = tmp_path / "elsewhere"
    shutil.copytree(tmp_path / "gold", copy)
    GoldStore.open(copy).verify()

    target = copy / "inputs" / "capacity_factor.npy"
    raw = bytearray(target.read_bytes())
    raw[-1] ^= 1
    target.write_bytes(bytes(raw))
    with pytest.raises(GoldFormatError, match="checksum"):
        GoldStore.open(copy).verify()

    target.unlink()
    with pytest.raises(GoldFormatError, match="missing"):
        GoldStore.open(copy).verify()


def test_a_wrong_shape_is_caught_on_load(tmp_path):
    write(tmp_path / "gold")
    path = tmp_path / "gold" / "inputs" / "capacity_factor.npy"
    np.save(path, np.zeros((N, T), dtype=np.float32))
    store = GoldStore.open(tmp_path / "gold")

    with pytest.raises(GoldFormatError, match="metadata says"):
        store.array("inputs/capacity_factor")
    with pytest.raises(GoldFormatError):
        store.verify()


@pytest.mark.parametrize(
    "edit",
    [
        lambda m: m["splits"]["train"].__setitem__(1, m["splits"]["train"][1] - 1),
        lambda m: m["axes"]["node"].__setitem__("labels_sha256", "0" * 64),
        lambda m: m.__setitem__("content_hash", "0" * 64),
    ],
)
def test_verify_catches_edited_metadata(tmp_path, edit):
    write(tmp_path / "gold")
    meta_file = tmp_path / "gold" / META_FILENAME
    meta = json.loads(meta_file.read_text())
    edit(meta)
    meta_file.write_text(json.dumps(meta))

    with pytest.raises(GoldFormatError, match="content hash"):
        GoldStore.open(tmp_path / "gold").verify()


def test_unknown_format_version_is_refused(tmp_path):
    write(tmp_path / "gold")
    meta_file = tmp_path / "gold" / META_FILENAME
    meta = json.loads(meta_file.read_text())
    meta_file.write_text(json.dumps(meta | {"format_version": 99}))

    with pytest.raises(GoldFormatError, match="format version"):
        GoldStore.open(tmp_path / "gold")


def test_cell_and_node_axes_live_in_one_store(tmp_path):
    writer = GoldWriter(tmp_path / "gold")
    writer.add_axis("time", TIME)
    writer.add_axis("node", NODES)
    writer.add_axis("cell", pl.DataFrame({"latitude": [0.0] * CELLS}))
    on_nodes = np.zeros((T, N), dtype=np.float32)
    on_cells = np.ones((T, CELLS), dtype=np.float32)
    writer.add_array(
        "weather/u100", on_nodes, axes=("time", "node"), unit="m/s", description="u"
    )
    writer.add_array(
        "cells/u100", on_cells, axes=("time", "cell"), unit="m/s", description="u"
    )
    writer.finish(splits=SPLITS)

    store = GoldStore.open(tmp_path / "gold")
    store.verify()

    assert store.array("weather/u100").shape == (T, N)
    assert store.array("cells/u100").shape == (T, CELLS)
    assert store.axis("cell").height == CELLS


@pytest.mark.parametrize(
    ("key", "array", "axes", "message"),
    [
        ("inputs/x", np.zeros((N, T), np.float32), ("time", "node"), "disagrees"),
        ("inputs/x", np.zeros((T, N), np.float32), ("time",), "disagrees"),
        ("inputs/x", np.zeros((T, N), np.float32), ("time", "cell"), "not been"),
        ("inputs/x", np.zeros((T, N), np.float64), ("time", "node"), "dtype"),
        ("other/x", np.zeros((T, N), np.float32), ("time", "node"), "bad array"),
        ("inputs/../x", np.zeros((T, N), np.float32), ("time", "node"), "bad array"),
    ],
)
def test_writer_refuses_a_bad_array(tmp_path, key, array, axes, message):
    writer = GoldWriter(tmp_path / "gold")
    writer.add_axis("time", TIME)
    writer.add_axis("node", NODES)

    with pytest.raises(GoldFormatError, match=message):
        writer.add_array(key, array, axes=axes, unit="-", description="")


def test_writer_refuses_a_time_axis_with_a_gap(tmp_path):
    with pytest.raises(GoldFormatError, match="one hour"):
        GoldWriter(tmp_path / "gold").add_axis("time", np.delete(TIME, 2))


def test_an_unfinished_folder_does_not_open(tmp_path):
    GoldWriter(tmp_path / "gold").add_axis("time", TIME)

    with pytest.raises(GoldFormatError, match="holds no gold"):
        GoldStore.open(tmp_path / "gold")


def test_reader_imports_no_heavy_packages():
    code = (
        "import sys, scripts.gold.store\n"
        "bad = [m for m in ('torch', 'sklearn', 'scripts.eda') if m in sys.modules]\n"
        "sys.exit(str(bad) if bad else 0)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
