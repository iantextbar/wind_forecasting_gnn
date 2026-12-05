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


def part_metadata(paths: DataPaths, source: str) -> pl.DataFrame:
    """One row per bronze part: rows, duplicate-key rows and time range.

    Bronze already counted these while building (D-028), so reading them here
    avoids grouping a whole large source by key, which does not fit in memory.
    Times are naive: ONS and INMET as stored, UTC sources (ERA5) in UTC.
    """
    meta = json.loads((paths.bronze / source / BRONZE_META_FILE).read_text())
    rows = [
        {
            "part": p["part"],
            "rows": p["rows"],
            "duplicate_key_rows": p.get("duplicate_key_rows", 0),
            "time_start": p.get("time_start"),
            "time_end": p.get("time_end"),
        }
        for p in meta["parts"]
    ]

    # Without removing the UTC offset, Polars silently parses such columns to null.
    # Strict parsing: any other unexpected spelling raises.
    return pl.DataFrame(rows).with_columns(
        pl.col("time_start", "time_end")
        .cast(pl.String)
        .str.strip_suffix("+00:00")
        .str.to_datetime()
    )
