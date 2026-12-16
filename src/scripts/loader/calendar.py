"""Calendar keys of gold's hours: local hour of day and month (D-022, D-038).

Keys follow ``scripts.silver.time.local_start``: an hour counts as the local hour
it **begins** in, so the label 04:00 UTC (00:00–01:00 Brasília) is hour 0.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from scripts.silver.time import local_start

HOURS_PER_DAY = 24
MONTHS_PER_YEAR = 12
# sin and cos of the hour of day, then of the month of year.
ENCODING_NAMES = ("sin_hour", "cos_hour", "sin_month", "cos_month")


def _local(time: np.ndarray) -> pl.Series:
    """Gold labels (naive UTC end of hour) → local start of the hour."""
    # Polars takes datetime64 in ms, us or ns, not gold's seconds.
    labels = pl.Series("time", time.astype("datetime64[us]"))

    return local_start(labels.dt.replace_time_zone("UTC"))


def local_hour(time: np.ndarray) -> np.ndarray:
    """``[T]`` int64, 0–23: Brasília hour at the start of each gold hour."""
    return _local(time).dt.hour().to_numpy().astype(np.int64)


def local_month(time: np.ndarray) -> np.ndarray:
    """``[T]`` int64, 1–12: Brasília month at the start of each gold hour."""
    return _local(time).dt.month().to_numpy().astype(np.int64)


def encodings(time: np.ndarray) -> np.ndarray:
    """``[T, C]`` float32, C = 4 (:data:`ENCODING_NAMES`): cyclic hour and month.

    Cyclic, so 23 h is next to 0 h and December next to January.
    """
    hour = 2 * np.pi * local_hour(time) / HOURS_PER_DAY
    month = 2 * np.pi * (local_month(time) - 1) / MONTHS_PER_YEAR

    return np.stack(
        [np.sin(hour), np.cos(hour), np.sin(month), np.cos(month)], axis=1
    ).astype(np.float32)
