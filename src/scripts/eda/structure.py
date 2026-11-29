"""Temporal and spatial structure of the target: memory, correlation, lead and lag.

Series are matrices ``X`` of shape ``[T, N]`` (hours × nodes) with NaN where a value
is masked. Correlations use only hours where both values exist, so masked hours
never count as zeros.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import polars as pl


def bearing_deg(lat1: pl.Expr, lon1: pl.Expr, lat2: pl.Expr, lon2: pl.Expr) -> pl.Expr:
    """Initial great-circle bearing from point 1 to 2, degrees clockwise from north."""
    phi1, phi2 = lat1.radians(), lat2.radians()
    dlmb = (lon2 - lon1).radians()
    y = dlmb.sin() * phi2.cos()
    x = phi1.cos() * phi2.sin() - phi1.sin() * phi2.cos() * dlmb.cos()

    return (pl.arctan2(y, x).degrees() + 360) % 360


def circular_mean_deg(degrees: pl.Expr) -> pl.Expr:
    """Mean direction of angles in degrees (averaging unit vectors, not numbers)."""
    rad = degrees.radians()
    return (pl.arctan2(rad.sin().mean(), rad.cos().mean()).degrees() + 360) % 360


def angle_difference_deg(a: pl.Expr, b: pl.Expr) -> pl.Expr:
    """Smallest absolute difference between two directions, in [0, 180] degrees."""
    d = (a - b).abs() % 360
    return pl.when(d > 180).then(360 - d).otherwise(d)


def _pearson(
    x: np.ndarray, mx: np.ndarray, y: np.ndarray, my: np.ndarray, outer: bool
) -> np.ndarray:
    """Pearson correlation over hours where both values exist.

    ``x``/``y`` are zero-filled and ``mx``/``my`` their validity masks (1/0), all
    ``[T, N]``. With ``outer`` every column of x is paired with every column of y
    (``[N, N]``); otherwise column i with column i (``[N]``).
    """
    if outer:
        prod = lambda a, b: a.T @ b  # noqa: E731
    else:
        prod = lambda a, b: (a * b).sum(axis=0)  # noqa: E731

    n = prod(mx, my)
    sx, sy = prod(x, my), prod(mx, y)
    sxx, syy = prod(x * x, my), prod(mx, y * y)
    sxy = prod(x, y)
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = sxy - sx * sy / n
        var = (sxx - sx * sx / n) * (syy - sy * sy / n)
        r = cov / np.sqrt(var)

    return np.where((n > 1) & (var > 0), r, np.nan)


def _prepare(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Columns centred (for numerical stability), NaN set to 0, and validity masks."""
    valid = ~np.isnan(x)
    centred = np.where(valid, x - np.nanmean(x, axis=0), 0.0)

    return centred, valid.astype(np.float64)


def _windows(t: int, k: int) -> tuple[slice, slice]:
    """Rows of x(t) and of x(t + k) that overlap."""
    return (slice(0, t - k), slice(k, t)) if k >= 0 else (slice(-k, t), slice(0, t + k))


def lagged_correlations(x: np.ndarray, max_lag: int) -> np.ndarray:
    """Correlation of node i at t with node j at t + k, for k in −max_lag…max_lag.

    Args:
        x: ``[T, N]`` hourly values, NaN where masked.
        max_lag: largest lag in steps.

    Returns:
        ``[2·max_lag + 1, N, N]``; entry ``[k + max_lag, i, j]`` is the Pearson
        correlation of ``x[t, i]`` with ``x[t + k, j]`` over the hours where both
        exist. A positive best ``k`` means i leads j.
    """
    c, m = _prepare(x)
    t = x.shape[0]
    out = np.empty((2 * max_lag + 1, x.shape[1], x.shape[1]))

    for k in range(-max_lag, max_lag + 1):
        a, b = _windows(t, k)
        out[k + max_lag] = _pearson(c[a], m[a], c[b], m[b], outer=True)

    return out


def autocorrelation(x: np.ndarray, lags: Sequence[int]) -> np.ndarray:
    """Autocorrelation of each column at each lag, over hours where both exist.

    Returns ``[len(lags), N]``.
    """
    c, m = _prepare(x)
    t = x.shape[0]
    out = np.empty((len(lags), x.shape[1]))

    for row, k in enumerate(lags):
        a, b = _windows(t, k)
        out[row] = _pearson(c[a], m[a], c[b], m[b], outer=False)

    return out


def moving_average(x: np.ndarray, window: int, min_count: int) -> np.ndarray:
    """Centred moving average of each column over ``window`` steps, ignoring NaN.

    A step gets NaN when fewer than ``min_count`` values exist in its window.
    Returns an array shaped like ``x`` (``[T, N]``).
    """
    valid = ~np.isnan(x)
    values = np.vstack([np.zeros((1, x.shape[1])), np.where(valid, x, 0.0)]).cumsum(
        axis=0
    )
    counts = np.vstack([np.zeros((1, x.shape[1])), valid]).cumsum(axis=0)
    t = x.shape[0]
    lo = np.clip(np.arange(t) - window // 2, 0, t)
    hi = np.clip(np.arange(t) - window // 2 + window, 0, t)
    total = values[hi] - values[lo]
    n = counts[hi] - counts[lo]

    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n >= min_count, total / n, np.nan)
