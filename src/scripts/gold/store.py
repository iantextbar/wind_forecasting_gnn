"""The gold file format: its writer and its reader (D-040).

Layout under the gold folder:
- ``_gold_meta.json``: format version, content hash, split ranges, one entry per
  axis and per array, and the build's provenance;
- ``axes/<name>.npy`` or ``axes/<name>s.parquet``: the labels of each named axis
  (``time``: datetime64[s], UTC, end of the hour; ``node``: one row per group);
- ``<role>/<name>.npy``: one array per file, on axes it names.

Needs only numpy and polars, so a training runtime can read gold without the
pipeline's other dependencies.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from scripts.utils.provenance import sha256_file

FORMAT_VERSION = 2
META_FILENAME = "_gold_meta.json"
AXES_DIR = "axes"
TIME_AXIS = "time"
ROLES = ("inputs", "targets", "weather", "static", "cells")
DTYPES = (np.dtype("float32"), np.dtype("bool"))

_TIME_DTYPE = np.dtype("datetime64[s]")
_HOUR = np.timedelta64(3600, "s")
_KEY_PATTERN = re.compile(rf"({'|'.join(ROLES)})/[a-z0-9_]+")

Axis = np.ndarray | pl.DataFrame


class GoldFormatError(ValueError):
    """A gold folder, or something written to it, breaks the format."""


class GoldWriter:
    """Writes one gold folder, normally a staging one that the build swaps in.

    Add the axes, then the arrays, then call :meth:`finish`. The metadata is
    written last, so an interrupted build leaves a folder that does not open.
    """

    def __init__(self, root: Path) -> None:
        if root.exists() and any(root.iterdir()):
            raise GoldFormatError(f"{root} is not empty")

        self._root = root
        self._axes: dict[str, dict] = {}
        self._arrays: dict[str, dict] = {}
        (root / AXES_DIR).mkdir(parents=True, exist_ok=True)

    def add_axis(self, name: str, labels: Axis) -> None:
        """Store the labels of axis ``name``: a 1-D array, or a table with one row
        per position. The time axis must step by exactly one hour, because windows
        are cut by index.
        """
        if name in self._axes:
            raise GoldFormatError(f"axis {name!r} added twice")
        if name == TIME_AXIS:
            _check_time(labels)

        if isinstance(labels, pl.DataFrame):
            file = f"{AXES_DIR}/{name}s.parquet"
            labels.write_parquet(self._root / file)
            # Hashed as text: parquet bytes can differ for the same rows.
            content = hashlib.sha256(labels.write_csv().encode()).hexdigest()
        else:
            if labels.ndim != 1:
                raise GoldFormatError(f"axis {name!r} must be 1-D, not {labels.shape}")
            file = f"{AXES_DIR}/{name}.npy"
            np.save(self._root / file, labels, allow_pickle=False)
            content = sha256_file(self._root / file)

        self._axes[name] = {
            "file": file,
            "length": len(labels),
            "sha256": sha256_file(self._root / file),
            "labels_sha256": content,
        }

    def add_array(
        self,
        key: str,
        array: np.ndarray,
        *,
        axes: Sequence[str],
        unit: str,
        description: str,
    ) -> None:
        """Store ``array`` as ``<key>.npy``.

        ``key`` is ``<role>/<name>``; ``axes`` names one added axis per dimension,
        and the shape must agree with their lengths.
        """
        if not _KEY_PATTERN.fullmatch(key):
            raise GoldFormatError(f"bad array name {key!r}; roles are {ROLES}")
        if key in self._arrays:
            raise GoldFormatError(f"array {key!r} added twice")
        if array.dtype not in DTYPES:
            raise GoldFormatError(f"{key}: dtype {array.dtype} is not one of {DTYPES}")
        if unknown := [a for a in axes if a not in self._axes]:
            raise GoldFormatError(f"{key}: axes {unknown} have not been added")
        expected = tuple(self._axes[a]["length"] for a in axes)
        if array.shape != expected:
            raise GoldFormatError(
                f"{key}: shape {array.shape} disagrees with axes {tuple(axes)} "
                f"= {expected}"
            )

        path = self._root / f"{key}.npy"
        path.parent.mkdir(exist_ok=True)
        np.save(path, np.ascontiguousarray(array), allow_pickle=False)
        missing = int(np.isnan(array).sum()) if array.dtype.kind == "f" else 0

        self._arrays[key] = {
            "role": key.split("/")[0],
            "axes": list(axes),
            "shape": list(array.shape),
            "dtype": array.dtype.name,
            "unit": unit,
            "description": description,
            "missing": missing,
            "sha256": sha256_file(path),
        }

    def finish(
        self,
        *,
        splits: Mapping[str, slice],
        provenance: Mapping[str, Any] | None = None,
    ) -> str:
        """Write the metadata and return the content hash.

        ``splits`` are half-open index ranges of the time axis, given in time order
        (train before validation before test, D-020). ``provenance`` (build
        fingerprint, git commit, download times) is stored as given and is not
        part of the content hash.
        """
        if TIME_AXIS not in self._axes:
            raise GoldFormatError("gold needs a time axis")
        ranges = _check_splits(splits, self._axes[TIME_AXIS]["length"])

        content_hash = _content_hash(self._axes, ranges, self._arrays)
        metadata = {
            "format_version": FORMAT_VERSION,
            "content_hash": content_hash,
            "splits": ranges,
            "axes": self._axes,
            "arrays": self._arrays,
            "provenance": dict(provenance or {}),
        }
        text = json.dumps(metadata, indent=2, ensure_ascii=False, default=str)
        (self._root / META_FILENAME).write_text(text, encoding="utf-8")

        return content_hash


@dataclass(frozen=True)
class GoldStore:
    """Read access to one gold folder; every array it returns is read-only."""

    root: Path
    metadata: dict
    mmap: bool = True

    @classmethod
    def open(cls, root: str | Path, mmap: bool = True) -> GoldStore:
        """Open the folder, refusing a format this code does not know.

        With ``mmap``, arrays are paged in from disk as they are indexed.
        """
        root = Path(root)
        meta_file = root / META_FILENAME
        if not meta_file.is_file():
            raise GoldFormatError(f"{root} holds no gold ({META_FILENAME} missing)")

        metadata = json.loads(meta_file.read_text(encoding="utf-8"))
        if (found := metadata.get("format_version")) != FORMAT_VERSION:
            raise GoldFormatError(
                f"{root}: format version {found!r}, this code reads {FORMAT_VERSION}"
            )

        return cls(root, metadata, mmap)

    @property
    def content_hash(self) -> str:
        return self.metadata["content_hash"]

    @property
    def time(self) -> np.ndarray:
        """``[T]`` datetime64[s], UTC, the end of each hour."""
        return self.axis(TIME_AXIS)

    @property
    def nodes(self) -> pl.DataFrame:
        """``N`` rows; row k is column k of every array with a node axis."""
        return self.axis("node")

    def axis(self, name: str) -> Axis:
        """The labels of one named axis."""
        path = self.root / self._entry("axes", name)["file"]
        if path.suffix == ".parquet":
            return pl.read_parquet(path)

        return self._load(path)

    def split(self, name: str) -> slice:
        """Index range of a D-020 split on the time axis."""
        return slice(*self._entry("splits", name))

    def names(self, role: str) -> list[str]:
        """Array names under ``role``, in the order they were written."""
        return [
            key.split("/", 1)[1]
            for key, entry in self.metadata["arrays"].items()
            if entry["role"] == role
        ]

    def info(self, key: str) -> dict:
        """Axes, shape, dtype, unit, description, missing count and checksum."""
        return dict(self._entry("arrays", key))

    def array(self, key: str) -> np.ndarray:
        """The array ``<role>/<name>``, on the axes ``info(key)["axes"]`` names."""
        entry = self._entry("arrays", key)
        array = self._load(self.root / f"{key}.npy")
        _check_layout(key, array, entry)

        return array

    def verify(self) -> None:
        """Raise unless every file is present, unchanged and of the recorded shape,
        and the labels, splits and checksums still give the content hash.

        Run it after copying gold to another machine.
        """
        axes = self.metadata["axes"]
        arrays = self.metadata["arrays"]
        files = {entry["file"]: entry["sha256"] for entry in axes.values()}
        files |= {f"{key}.npy": entry["sha256"] for key, entry in arrays.items()}

        if missing := [f for f in files if not (self.root / f).is_file()]:
            raise GoldFormatError(f"{self.root}: missing files {missing}")
        if changed := [f for f, h in files.items() if sha256_file(self.root / f) != h]:
            raise GoldFormatError(f"{self.root}: checksum differs for {changed}")

        for key, entry in arrays.items():
            array = self.array(key)
            expected = [axes[a]["length"] for a in entry["axes"]]
            if list(array.shape) != expected:
                raise GoldFormatError(
                    f"{key}: shape {array.shape} disagrees with axes {entry['axes']}"
                )

        splits = self.metadata["splits"]
        if _content_hash(axes, splits, arrays) != self.content_hash:
            raise GoldFormatError(
                f"{self.root}: metadata differs from its content hash"
            )

    def _entry(self, section: str, name: str) -> Any:
        try:
            return self.metadata[section][name]
        except KeyError:
            known = sorted(self.metadata[section])
            raise KeyError(f"no {section} entry {name!r}; known: {known}") from None

    def _load(self, path: Path) -> np.ndarray:
        if not path.is_file():
            raise GoldFormatError(f"missing file {path}")
        array = np.load(path, mmap_mode="r" if self.mmap else None, allow_pickle=False)
        array.flags.writeable = False

        return array


def _content_hash(
    axes: Mapping[str, dict],
    splits: Mapping[str, list[int]],
    arrays: Mapping[str, dict],
) -> str:
    """Changes only when the data does: labels, arrays and the split ranges
    (they decide which hours a run trains and is scored on), not provenance.
    """
    payload = {
        "axes": {name: entry["labels_sha256"] for name, entry in axes.items()},
        "splits": splits,
        "arrays": {
            key: [entry["axes"], entry["sha256"]] for key, entry in arrays.items()
        },
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _check_layout(key: str, array: np.ndarray, entry: dict) -> None:
    found = (list(array.shape), array.dtype.name)
    if found != (entry["shape"], entry["dtype"]):
        raise GoldFormatError(
            f"{key}: file holds {found}, metadata says "
            f"{(entry['shape'], entry['dtype'])}"
        )


def _check_splits(splits: Mapping[str, slice], length: int) -> dict[str, list[int]]:
    """``[start, stop]`` per split, after checking they are integer ranges inside
    ``0..length`` that follow one another in the given order without overlap: a
    shared hour would let training data reach model selection or the test score.
    """
    ranges: dict[str, list[int]] = {}
    previous_stop, previous = 0, None
    for name, part in splits.items():
        bounds = (part.start, part.stop)
        if part.step is not None or not all(isinstance(b, Integral) for b in bounds):
            raise GoldFormatError(f"split {name!r} = {part} needs integer bounds")
        start, stop = (int(b) for b in bounds)  # numpy integers are not JSON
        if not 0 <= start <= stop <= length:
            raise GoldFormatError(f"split {name!r} = {part} outside 0..{length}")
        if start < previous_stop:
            raise GoldFormatError(
                f"split {name!r} = {part} starts before {previous!r} ends "
                f"({previous_stop}): splits overlap or are out of time order"
            )
        ranges[name] = [start, stop]
        previous_stop, previous = stop, name

    return ranges


def _check_time(labels: Axis) -> None:
    if not isinstance(labels, np.ndarray) or labels.dtype != _TIME_DTYPE:
        raise GoldFormatError(f"the time axis must be a {_TIME_DTYPE} array")
    if labels.size and (np.diff(labels) != _HOUR).any():
        raise GoldFormatError("the time axis must step by exactly one hour")
