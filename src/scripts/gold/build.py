"""The gold build: write every array into a staging folder, check it, swap it in.

All of gold is rebuilt together, so its arrays always come from the same silver
(D-040). The build is skipped while the silver fingerprints, the registry and the
code are unchanged; a failed build leaves the previous gold in place.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

from scripts.gold.channels import CHANNELS, ChannelSpec
from scripts.gold.checks import run_checks
from scripts.gold.hourly import GoldBuildError, hourly_array
from scripts.gold.static import GEOMETRY, geometry, node_table
from scripts.gold.store import (
    FORMAT_VERSION,
    TIME_AXIS,
    GoldFormatError,
    GoldStore,
    GoldWriter,
)
from scripts.silver.build import LayerReader, Reader, input_metadata
from scripts.silver.config import SilverConfig
from scripts.silver.splits import SPLITS
from scripts.silver.time import hour_grid, local_to_utc, study_window
from scripts.utils.files import swap_into_place
from scripts.utils.paths import DataPaths
from scripts.utils.provenance import git_commit, hash_sources

logger = logging.getLogger(__name__)

NODE_AXIS = "node"
NODE_TABLE = "nodes"

# The code gold depends on. Silver is included for the splits and time convention,
# which change gold even before silver is rebuilt.
_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
_CODE_DIRS = tuple(_SCRIPTS_DIR / name for name in ("gold", "silver", "utils"))


@dataclass(frozen=True)
class GoldReport:
    status: str  # "built" or "skipped"
    content_hash: str


def time_axis(config: SilverConfig) -> np.ndarray:
    """``[T]`` datetime64[s]: the UTC end of every hour of the study period."""
    hours = hour_grid(study_window(config)).dt.replace_time_zone(None)

    return hours.to_numpy().astype("datetime64[s]")


def split_ranges(time: np.ndarray) -> dict[str, slice]:
    """Index range of each D-020 split on ``time``, matching ``silver.splits``.

    A label belongs to a split while it is at or before the split's local end.
    """
    ranges, start = {}, 0
    for name, end in SPLITS:
        bound = np.datetime64(local_to_utc(end).replace(tzinfo=None), "s")
        stop = int(np.searchsorted(time, bound, side="right"))
        ranges[name] = slice(start, stop)
        start = stop

    return ranges


def write_gold(
    root: Path,
    reader: Reader,
    config: SilverConfig,
    channels: Sequence[ChannelSpec] = CHANNELS,
    provenance: dict | None = None,
) -> str:
    """Write gold from silver into the empty folder ``root``; return its content
    hash. Arrays are built and written one at a time.
    """
    time = time_axis(config)
    nodes = node_table(reader)
    logger.info("gold axes: %d hours × %d nodes", len(time), nodes.height)

    writer = GoldWriter(root)
    writer.add_axis(TIME_AXIS, time)
    writer.add_axis(NODE_AXIS, nodes)

    for spec in channels:
        array = hourly_array(spec, reader, time, nodes)
        writer.add_array(
            spec.key,
            array,
            axes=spec.axes,
            unit=spec.unit,
            description=spec.description,
        )
        logger.info("%s: %s %s", spec.key, array.dtype, list(array.shape))

    for name, array in geometry(nodes).items():
        writer.add_array(
            f"static/{name}",
            array,
            axes=(NODE_AXIS, NODE_AXIS),
            unit=GEOMETRY[name].unit,
            description=GEOMETRY[name].description,
        )

    return writer.finish(splits=split_ranges(time), provenance=provenance)


def build_gold(
    paths: DataPaths,
    config: SilverConfig,
    channels: Sequence[ChannelSpec] = CHANNELS,
    *,
    force: bool = False,
    run_log: str | None = None,
) -> GoldReport:
    """Build ``gold/`` from the silver on disk, unless it is up to date."""
    tables = sorted({NODE_TABLE, *(spec.table for spec in channels)})
    fingerprints, downloads = silver_lineage(paths, tables)
    fingerprint = _fingerprint(config, channels, fingerprints)

    if not force and (existing := _open_existing(paths.gold)) is not None:
        unchanged = existing.metadata["provenance"].get("fingerprint") == fingerprint
        if unchanged and _is_intact(existing):
            logger.info("gold: up to date, skipped")
            return GoldReport("skipped", existing.content_hash)

    provenance = {
        "fingerprint": fingerprint,
        "built_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "run_log": run_log,
        "numpy_version": np.__version__,
        "polars_version": pl.__version__,
        "config": config.describe(),
        "silver": fingerprints,
        "raw_modified_utc": downloads,
    }
    reader = LayerReader(paths)
    staging = paths.root / f".{paths.gold.name}.staging"
    shutil.rmtree(staging, ignore_errors=True)  # leftover of an interrupted build

    try:
        content_hash = write_gold(staging, reader, config, channels, provenance)
        run_checks(GoldStore.open(staging), reader, config, channels)
        swap_into_place(staging, paths.gold)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    logger.info("gold: built, content hash %s", content_hash)
    return GoldReport("built", content_hash)


def silver_lineage(
    paths: DataPaths, tables: Sequence[str]
) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Fingerprints of the silver ``tables``, and the download-time range of every
    raw source behind them, found by following their silver inputs.

    Raises if a table was built from another version of an input, silver or
    bronze, than the one on disk: gold would keep the old values without saying so
    (a rebuilt bronze, such as final ERA5 replacing the preliminary release).
    """
    fingerprints: dict[str, str] = {}
    downloads: dict[str, list[str]] = {}
    pending, seen = list(tables), set()

    while pending:
        table = pending.pop()
        if table in seen:
            continue
        seen.add(table)

        meta = _built_metadata(paths, f"silver/{table}")
        if table in tables:
            fingerprints[table] = meta["fingerprint"]

        for ref, entry in meta["inputs"].items():
            if entry["fingerprint"] != _built_metadata(paths, ref)["fingerprint"]:
                raise GoldBuildError(
                    f"silver table {table!r} was built from an older {ref!r}; "
                    "run `python -m scripts.silver` to rebuild it"
                )

            layer, name = ref.split("/", 1)
            if layer == "silver":
                pending.append(name)
            elif times := entry.get("raw_modified_utc"):
                known = downloads.get(ref, times)
                downloads[ref] = [min(known[0], times[0]), max(known[1], times[1])]

    return dict(sorted(fingerprints.items())), dict(sorted(downloads.items()))


def _built_metadata(paths: DataPaths, ref: str) -> dict:
    meta = input_metadata(paths, ref)
    if meta is None:
        raise GoldBuildError(f"{ref!r} has not been built")

    return meta


def code_hash() -> str:
    """SHA-256 over the source files of the gold, silver and utils packages."""
    return hash_sources(_CODE_DIRS)


def _fingerprint(
    config: SilverConfig,
    channels: Sequence[ChannelSpec],
    silver: dict[str, str],
) -> str:
    registry = [
        asdict(spec) | {"finish": getattr(spec.finish, "__name__", None)}
        for spec in channels
    ]
    payload = {
        "format_version": FORMAT_VERSION,
        "silver": silver,
        "registry": registry,
        "code": code_hash(),
        "config": config.describe(),
        "numpy": np.__version__,
        "polars": pl.__version__,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _is_intact(store: GoldStore) -> bool:
    try:
        store.verify()
    except GoldFormatError as error:
        logger.warning("gold on disk is damaged, rebuilding: %s", error)
        return False

    return True


def _open_existing(root: Path) -> GoldStore | None:
    """The gold on disk, or None if there is none this code can read."""
    try:
        return GoldStore.open(root)
    except (GoldFormatError, json.JSONDecodeError):
        return None
