"""Reading the bronze layer for analysis, and recording which build was analysed."""

from __future__ import annotations

import json
from collections.abc import Sequence

import polars as pl

from scripts.utils.paths import DataPaths

BRONZE_META_FILE = "_bronze_meta.json"
_PROVENANCE_FIELDS = ("rows", "fingerprint", "built_at_utc", "git_commit")


def scan(paths: DataPaths, source: str, columns: Sequence[str]) -> pl.LazyFrame:
    """Lazy scan of one bronze source, restricted to ``columns``.

    Columns are mandatory: selecting them up front is what keeps queries on the
    largest sources within memory.
    """
    return pl.scan_parquet(paths.bronze / source / "*.parquet").select(columns)


def provenance(paths: DataPaths, sources: Sequence[str]) -> pl.DataFrame:
    """One row per source: its row count, content fingerprint and build.

    Printed at the top of each notebook, so committed outputs name the exact
    bronze build that produced them.
    """
    rows = []
    for source in sources:
        meta = json.loads((paths.bronze / source / BRONZE_META_FILE).read_text())
        rows.append({"source": source} | {k: meta[k] for k in _PROVENANCE_FIELDS})

    return pl.DataFrame(rows)
