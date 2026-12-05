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


def predictor_gain(
    r_own: np.ndarray, r_cross: np.ndarray, r_sync: np.ndarray
) -> np.ndarray:
    """Explained variance gained by adding node i's value at t to node j's own.

    The target is ``x_j(t + h)``; the predictors are ``x_j(t)`` alone, or with
    ``x_i(t)`` (least squares, standardized). Built from correlations, so it needs
    no refit per pair.

    Args:
        r_own: ``[N]``, corr(x_j(t), x_j(t + h)).
        r_cross: ``[N, N]``, entry ``[i, j]`` = corr(x_i(t), x_j(t + h)).
        r_sync: ``[N, N]``, entry ``[i, j]`` = corr(x_i(t), x_j(t)).

    Returns:
        ``[N, N]`` gain in R² (entry ``[i, j]``), NaN on the diagonal. Correlations
        estimated over different hours (masked values) make it approximate: it can
        be slightly negative.
    """
    own = r_own[None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        r2 = (own**2 + r_cross**2 - 2 * own * r_cross * r_sync) / (1 - r_sync**2)
    gain = r2 - own**2
    np.fill_diagonal(gain, np.nan)

    return gain


def held_out_best(
    select: np.ndarray, evaluate: np.ndarray, allowed: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """For each column j, the row i with the largest ``select[i, j]``, scored on
    ``evaluate[i, j]``.

    Choosing on one period and scoring on another removes the optimism of picking
    the best of many candidates. Only rows with ``allowed[i, j]`` compete.

    Returns:
        ``(index, value)``, each ``[N]``: the chosen row (-1 if none is allowed)
        and its ``evaluate`` value (NaN if none).
    """
    masked = np.where(allowed & ~np.isnan(select), select, -np.inf)
    index = np.argmax(masked, axis=0)
    found = np.isfinite(masked[index, np.arange(masked.shape[1])])
    value = np.where(found, evaluate[index, np.arange(evaluate.shape[1])], np.nan)

    return np.where(found, index, -1), value


def pair_sectors(
    lat: np.ndarray, lon: np.ndarray, wind_from_deg: np.ndarray, half_angle_deg: float
) -> tuple[np.ndarray, np.ndarray]:
    """Which nodes lie upwind and downwind of each node.

    Node i is **upstream** of j when the bearing from i to j is within
    ``half_angle_deg`` of where j's prevailing wind blows to (air passes i, then j);
    **downstream** when it is within ``half_angle_deg`` of where the wind comes
    from. Inputs are ``[N]`` (degrees; NaN direction: neither).

    Returns:
        ``(upstream, downstream)``, boolean ``[N, N]`` with entry ``[i, j]``.
    """
    n = len(lat)
    i, j = (a.ravel() for a in np.meshgrid(np.arange(n), np.arange(n), indexing="ij"))
    frame = pl.DataFrame(
        {
            "lat_i": lat[i],
            "lon_i": lon[i],
            "lat_j": lat[j],
            "lon_j": lon[j],
            "from_j": wind_from_deg[j],
        },
        nan_to_null=True,
    )
    bearing = bearing_deg(
        pl.col("lat_i"), pl.col("lon_i"), pl.col("lat_j"), pl.col("lon_j")
    )
    angles = frame.select(
        angle_difference_deg(bearing, (pl.col("from_j") + 180) % 360).alias("to"),
        angle_difference_deg(bearing, pl.col("from_j")).alias("from"),
    )
    off_diagonal = i != j

    def within(col: str) -> np.ndarray:
        inside = angles[col].fill_null(np.inf).to_numpy() < half_angle_deg
        return (inside & off_diagonal).reshape(n, n)

    return within("to"), within("from")


def peak_lag(corr: np.ndarray, max_lag: int) -> tuple[np.ndarray, np.ndarray]:
    """Lag of the highest correlation for every pair, and that correlation.

    Args:
        corr: ``[2·max_lag + 1, N, N]`` from :func:`lagged_correlations`.
        max_lag: the same ``max_lag``.

    Returns:
        ``(lag, value)``, each ``[N, N]``; a positive lag at ``[i, j]`` means i
        leads j. Pairs with no correlation at any lag get lag 0 and NaN.
    """
    filled = np.nan_to_num(corr, nan=-np.inf)
    index = np.argmax(filled, axis=0)
    value = np.take_along_axis(corr, index[None], axis=0)[0]

    return np.where(np.isnan(value), 0, index - max_lag), value
