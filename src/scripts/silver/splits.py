"""The chronological splits (D-020), on silver's time labels.

Shared by every layer above silver, so the bounds are stated once.
"""

from __future__ import annotations

from datetime import datetime

import polars as pl

from scripts.silver.time import TIME, local_to_utc

# Brasília local time, each split [previous end, end).
SPLITS: tuple[tuple[str, datetime], ...] = (
    ("train", datetime(2024, 11, 1)),
    ("validation", datetime(2025, 11, 1)),
    ("test", datetime(2026, 11, 1)),
)
SPLIT_NAMES = tuple(name for name, _ in SPLITS)


def split_of(col: str = TIME) -> pl.Expr:
    """D-020 split of an end-labelled UTC time.

    An interval [label − step, label) starts before a local bound B iff label ≤ B
    in UTC, for labels and bounds on the step's grid; no step is needed.
    """
    expr = pl.lit(None, dtype=pl.String)
    for name, end in reversed(SPLITS):
        expr = (
            pl.when(pl.col(col) <= local_to_utc(end)).then(pl.lit(name)).otherwise(expr)
        )
    return expr.alias("split")
