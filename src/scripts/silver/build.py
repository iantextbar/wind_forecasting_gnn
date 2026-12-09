"""Silver build harness: one shared shell around pure table transforms (D-038).

Each silver table is a :class:`SilverTable`: its inputs, its pandera schema, its keys
and a build. Builds are pure: they read only through the injected :class:`Reader`
and return frames plus counts of what they dropped or masked. This module does all
the I/O: build order, skipping, validation, sorting, atomic writes and metadata.

Layout of ``silver/<table>/``:
- ``part-NNNNN.parquet``: one part for a whole table; for a parted table one per
  UTC month (numbered in time order) or per batch of nodes; each sorted by keys.
- ``_silver_meta.json``: fingerprint, inputs and their fingerprints, config, code
  hash, git commit, counts, rows and parts.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from graphlib import TopologicalSorter
from importlib.metadata import version
from pathlib import Path
from typing import Any, Protocol

import pandera.polars as pa
import polars as pl

from scripts.silver.config import SilverConfig
from scripts.silver.time import TIME, Window, hour_grid, month_windows, study_window
from scripts.utils.files import swap_into_place
from scripts.utils.paths import DataPaths
from scripts.utils.provenance import git_commit

logger = logging.getLogger(__name__)

META_FILENAME = "_silver_meta.json"
BRONZE_META_FILENAME = "_bronze_meta.json"
PART_NAME_TEMPLATE = "part-{index:05d}.parquet"
PARQUET_COMPRESSION = "zstd"
BRONZE, SILVER = "bronze", "silver"

# The code a silver table depends on: a change here rebuilds every table. Hashing
# the files, not asking git, also catches uncommitted edits and works on Colab.
_CODE_DIRS = (
    Path(__file__).resolve().parent,
    Path(__file__).resolve().parents[1] / "utils",
)


class SilverBuildError(RuntimeError):
    """A table failed its checks; its previous output is left untouched."""


class Reader(Protocol):
    """Where builds read their inputs; tests pass in-memory frames instead."""

    def bronze(self, source: str, columns: Sequence[str]) -> pl.LazyFrame: ...

    def silver(self, table: str, columns: Sequence[str]) -> pl.LazyFrame: ...


@dataclass(frozen=True)
class LayerReader:
    """Reads bronze and silver tables from disk, columns selected up front."""

    paths: DataPaths

    def bronze(self, source: str, columns: Sequence[str]) -> pl.LazyFrame:
        return pl.scan_parquet(self.paths.bronze / source / "*.parquet").select(columns)

    def silver(self, table: str, columns: Sequence[str]) -> pl.LazyFrame:
        return pl.scan_parquet(self.paths.silver / table / "*.parquet").select(columns)


@dataclass
class Built:
    """A build's output and its counts (rows dropped or values masked, by reason)."""

    frame: pl.DataFrame
    counts: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class WholeBuild:
    """The table needs whole series at once (rules spanning months, D-032)."""

    run: Callable[[Reader, SilverConfig], Built]


def by_month(shared: Any, config: SilverConfig) -> list[Window]:
    """The default partition: UTC months of labels over the study period."""
    return month_windows(config)


def _nothing(reader: Reader, config: SilverConfig) -> None:
    return None


@dataclass(frozen=True)
class PartedBuild:
    """The table is built and stored one part at a time, to bound memory.

    Parts follow the data's natural partition (D-038): UTC months for tables whose
    rows only need their own month, batches of nodes for whole-series rules.
    ``prepare`` loads what every part shares (node positions, membership) once;
    ``parts`` lists the parts from it; ``run`` builds one.
    """

    run: Callable[[Any, Any, Reader, SilverConfig], Built]
    parts: Callable[[Any, SilverConfig], Sequence[Any]] = by_month
    prepare: Callable[[Reader, SilverConfig], Any] = _nothing


@dataclass(frozen=True)
class SilverTable:
    """One silver table: what it reads, how it is built and what it must satisfy.

    Attributes:
        name: directory name under ``silver/``.
        inputs: ``"bronze/<source>"`` or ``"silver/<table>"`` references.
        schema: pandera model every part must pass (dtypes, ranges, no extra column).
        keys: unique per row; also the sort order.
        build: :class:`WholeBuild` or :class:`PartedBuild`.
        grid_entity: if set, the table holds every (entity, hour) of the study
            period exactly once (R1); this names the entity column.
    """

    name: str
    inputs: tuple[str, ...]
    schema: type[pa.DataFrameModel]
    keys: tuple[str, ...]
    build: WholeBuild | PartedBuild
    grid_entity: str | None = None

    def silver_inputs(self) -> list[str]:
        return [ref.split("/", 1)[1] for ref in self.inputs if ref.startswith(SILVER)]


@dataclass(frozen=True)
class SilverReport:
    table: str
    status: str  # "built" or "skipped"
    rows: int
    parts: int


def build_all(
    tables: Mapping[str, SilverTable],
    paths: DataPaths,
    config: SilverConfig,
    names: Iterable[str] | None = None,
    *,
    force: bool = False,
    run_log: str | None = None,
) -> list[SilverReport]:
    """Build the selected tables (default: all) in dependency order.

    A table whose silver inputs are not selected reads them as they are on disk. A
    failure stops the run: every later table may depend on the failed one.
    """
    selected = list(tables) if names is None else list(names)
    if unknown := sorted(set(selected) - set(tables)):
        raise ValueError(f"unknown tables {unknown}; known: {sorted(tables)}")

    order = build_order(tables, selected)
    logger.info("silver build order: %s", order)
    reader = LayerReader(paths)
    return [
        build_table(tables[name], paths, config, reader, force=force, run_log=run_log)
        for name in order
    ]


def build_order(
    tables: Mapping[str, SilverTable], selected: Sequence[str]
) -> list[str]:
    """``selected`` sorted so every table comes after the silver tables it reads."""
    for table in tables.values():
        if missing := set(table.silver_inputs()) - set(tables):
            raise ValueError(f"{table.name} reads unknown silver tables {missing}")

    graph = {
        name: set(tables[name].silver_inputs()) & set(selected) for name in selected
    }
    return list(TopologicalSorter(graph).static_order())


def build_table(
    table: SilverTable,
    paths: DataPaths,
    config: SilverConfig,
    reader: Reader,
    *,
    force: bool = False,
    run_log: str | None = None,
) -> SilverReport:
    """Build ``silver/<table.name>/``, unless its fingerprint is unchanged."""
    inputs = input_fingerprints(table, paths)
    fingerprint = _fingerprint(table, config, inputs)
    output_dir = paths.silver / table.name

    existing = _read_metadata(output_dir)
    if not force and existing is not None and existing["fingerprint"] == fingerprint:
        logger.info("%s: up to date, skipped", table.name)
        return SilverReport(
            table.name, "skipped", existing["rows"], len(existing["parts"])
        )

    staging = paths.silver / f".{table.name}.staging"
    shutil.rmtree(staging, ignore_errors=True)  # leftover of an interrupted build
    staging.mkdir(parents=True)

    try:
        parts, counts = _write_parts(table, config, reader, staging)
        metadata = _metadata(table, config, fingerprint, inputs, parts, counts, run_log)
        meta_text = json.dumps(metadata, indent=2, ensure_ascii=False, default=str)
        (staging / META_FILENAME).write_text(meta_text)
        swap_into_place(staging, output_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    logger.info(
        "%s: built %d part(s), %d rows; counts %s",
        table.name,
        len(parts),
        metadata["rows"],
        dict(counts),
    )
    return SilverReport(table.name, "built", metadata["rows"], len(parts))


def _write_parts(
    table: SilverTable, config: SilverConfig, reader: Reader, staging: Path
) -> tuple[list[dict], Counter[str]]:
    counts: Counter[str] = Counter()
    parts: list[dict] = []

    study = study_window(config)
    if isinstance(table.build, WholeBuild):
        jobs = [(study, lambda: table.build.run(reader, config))]
    else:
        shared = table.build.prepare(reader, config)
        jobs = [
            (part, lambda part=part: table.build.run(part, shared, reader, config))
            for part in table.build.parts(shared, config)
        ]

    for index, (part, job) in enumerate(jobs):
        built = job()
        window = part if isinstance(part, Window) else study
        frame = check_frame(table, built.frame, window)
        name = PART_NAME_TEMPLATE.format(index=index)
        frame.write_parquet(staging / name, compression=PARQUET_COMPRESSION)

        counts.update(built.counts)
        parts.append({"part": name, "rows": frame.height, **_time_range(frame)})
        logger.debug("%s: %s (%s), %d rows", table.name, name, part, frame.height)

    return parts, counts


def check_frame(
    table: SilverTable, frame: pl.DataFrame, window: Window
) -> pl.DataFrame:
    """Validate one part against the table's contract; return it sorted by its keys.

    Checks: the pandera schema (dtypes, ranges, no undeclared column), no NaN (a
    missing value is null: Polars orders NaN above every number, so a range check
    would let it through), unique keys, and for grid tables every (entity, hour) of
    ``window`` exactly once.
    """
    try:
        frame = table.schema.validate(frame)
    except pa.errors.SchemaError as error:
        raise SilverBuildError(f"{table.name}: schema check failed: {error}") from error

    floats = [c for c, dtype in frame.schema.items() if dtype.is_float()]
    nans = frame.select(pl.col(floats).is_nan().sum()).row(0) if floats else ()
    if found := {c: n for c, n in zip(floats, nans, strict=True) if n}:
        raise SilverBuildError(f"{table.name}: NaN (missing must be null): {found}")

    duplicated = frame.select(table.keys).is_duplicated().sum()
    if duplicated:
        raise SilverBuildError(
            f"{table.name}: {duplicated} rows repeat a key {table.keys}"
        )

    if table.grid_entity is not None:
        check_complete_grid(frame, table.grid_entity, hour_grid(window), table.name)

    return frame.sort(table.keys)


def check_complete_grid(
    frame: pl.DataFrame, entity: str, hours: pl.Series, context: str
) -> None:
    """Every entity of ``frame`` has every label of ``hours`` (keys already unique)."""
    if frame.is_empty():
        raise SilverBuildError(f"{context}: no rows")

    outside = frame.filter(~pl.col(TIME).is_in(hours.implode())).height
    entities = frame[entity].n_unique()
    if outside or frame.height != entities * hours.len():
        raise SilverBuildError(
            f"{context}: not a complete grid: {frame.height} rows for {entities} "
            f"entities × {hours.len()} hours, {outside} outside the window"
        )


def input_fingerprints(table: SilverTable, paths: DataPaths) -> dict[str, dict]:
    """Each input's fingerprint and build time, from its layer's metadata file.

    For bronze inputs, also the range of the raw files' modification times: the
    closest record of their download dates until a manifest exists.
    """
    inputs = {}
    for ref in table.inputs:
        layer, name = ref.split("/", 1)
        directory = (paths.bronze if layer == BRONZE else paths.silver) / name
        meta_file = BRONZE_META_FILENAME if layer == BRONZE else META_FILENAME
        meta = _read_metadata(directory, meta_file)
        if meta is None:
            raise SilverBuildError(f"{table.name}: input {ref} has not been built")

        entry = {
            "fingerprint": meta["fingerprint"],
            "built_at_utc": meta["built_at_utc"],
        }
        downloaded = [p.get("raw_modified_utc") for p in meta.get("parts", [])]
        if downloaded := sorted(d for d in downloaded if d):
            entry["raw_modified_utc"] = [downloaded[0], downloaded[-1]]
        inputs[ref] = entry

    return inputs


def code_hash() -> str:
    """SHA-256 over the source files of the silver and utils packages."""
    digest = hashlib.sha256()
    for directory in _CODE_DIRS:
        for path in sorted(directory.glob("*.py")):
            digest.update(f"{directory.name}/{path.name}".encode())
            digest.update(path.read_bytes())

    return digest.hexdigest()


def _fingerprint(table: SilverTable, config: SilverConfig, inputs: dict) -> str:
    payload = {
        "table": table.name,
        "config": config.describe(),
        "inputs": {ref: entry["fingerprint"] for ref, entry in sorted(inputs.items())},
        "code": code_hash(),
        "polars": pl.__version__,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _time_range(frame: pl.DataFrame) -> dict:
    if TIME not in frame.columns or frame.is_empty():
        return {}
    return {"time_start": frame[TIME].min(), "time_end": frame[TIME].max()}


def _read_metadata(directory: Path, filename: str = META_FILENAME) -> dict | None:
    meta_path = directory / filename
    if not meta_path.is_file():
        return None
    return json.loads(meta_path.read_text())


def _metadata(
    table: SilverTable,
    config: SilverConfig,
    fingerprint: str,
    inputs: dict,
    parts: list[dict],
    counts: Counter[str],
    run_log: str | None,
) -> dict:
    return {
        "table": table.name,
        "built_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "fingerprint": fingerprint,
        "git_commit": git_commit(),
        "code_hash": code_hash(),
        "run_log": run_log,
        "polars_version": pl.__version__,
        "pandera_version": version("pandera"),
        "config": config.describe(),
        "inputs": inputs,
        "keys": list(table.keys),
        "rows": sum(part["rows"] for part in parts),
        "counts": dict(sorted(counts.items())),
        "parts": parts,
    }
