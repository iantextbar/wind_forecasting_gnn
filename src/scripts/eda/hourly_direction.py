"""Does a source's information follow the hourly wind? (``14_hourly_direction``)

The paper's claim is that hourly weather builds better edges than the fixed
prevailing direction (D-004, D-035, D-037). ``09`` measured what a source group adds
using only the target's fixed SIGEL direction. Here the train hours of each pair are
split by the hourly ERA5 wind (its alignment with the pair's bearing, its angle to
SIGEL's direction, its speed), and the lagged correlation and the held-out gain are
measured on each class of hours. A second part interpolates the 850 hPa wind of the
context grid (D-019) to the groups, to ask which level's speed times the delays.

Train only (D-031): the answers shape the edges. Matrices are ``[T, N]`` (hours ×
groups) with NaN where a value is masked, the group is inactive or ERA5 is missing.
Directions are degrees clockwise from north; ``u`` is eastward and ``v`` northward
wind (m/s). Hour classes are integer codes ``[T]`` or ``[T, P]``, −1 where the wind
is missing; a class is known at the forecast origin (D-023's hindcast assumption:
ERA5 at t is available at t).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import polars as pl

from scripts.bronze.specs import SOURCES
from scripts.eda.spatial_decay import lagged
from scripts.eda.structure import lagged_correlations
from scripts.silver.build import LayerReader
from scripts.silver.config import SilverConfig
from scripts.silver.nodes import GROUP
from scripts.silver.time import HOUR, TIME, Window, month_windows
from scripts.silver.weather import CELL_KEYS, ERA5_TIME, node_cells
from scripts.utils.geo import bearing_deg
from scripts.utils.paths import DataPaths

logger = logging.getLogger(__name__)

FULL_CIRCLE_DEG = 360.0
HALF_CIRCLE_DEG = 180.0
KMH_PER_MS = 3.6
HOURS_PER_DAY = 24
# D-004's fixed-direction rule: j is downwind of i when the bearing i → j lies
# within 45° of where i's wind blows to. The same angle splits the hourly classes,
# so a class boundary is the boundary at which a hard mask would switch.
ALIGNMENT_DEG = 45.0
ALIGNED_COS = float(np.cos(np.radians(ALIGNMENT_DEG)))
ALIGNMENT_CLASSES = ("toward", "cross", "away")
# Hourly direction against SIGEL's: within D-004's 45°, veered, or more than a
# right angle off (the wind then has a component from the SIGEL-downwind group).
DISAGREEMENT_EDGES_DEG = (45.0, 90.0)
DISAGREEMENT_CLASSES = ("agree ≤ 45°", "45–90°", "> 90°")
SPEED_CLASSES = ("weak", "middle", "strong")
# A week of hours: below it a class's lagged correlation is too noisy to read
# (standard error ≈ 0.08 at r ≈ 0); hours of a rare class cluster in episodes, so
# the effective count is smaller still.
MIN_CLASS_HOURS = 168
# Lags 1…6 h cover the leads seen between groups 50–300 km apart (``09`` §4).
LEAD_WINDOW_H = 6
# Weather regimes last a few days, so days are resampled in weekly blocks: a
# block keeps an episode of unusual wind together.
BLOCK_DAYS = 7
CELLS_PER_POINT = 4


# --- hourly wind geometry ---------------------------------------------------------


def wind_to_deg(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Direction the wind blows **toward**, degrees clockwise from north, same
    shape as ``u``; NaN where u or v is NaN or both are 0."""
    with np.errstate(invalid="ignore"):
        out = (np.degrees(np.arctan2(u, v)) + FULL_CIRCLE_DEG) % FULL_CIRCLE_DEG
    return np.where((u == 0) & (v == 0), np.nan, out)


def angle_between_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest absolute difference between two directions, in [0, 180] degrees."""
    d = np.abs(np.asarray(a) - np.asarray(b)) % FULL_CIRCLE_DEG
    return np.where(d > HALF_CIRCLE_DEG, FULL_CIRCLE_DEG - d, d)


def alignment_cos(u: np.ndarray, v: np.ndarray, bearing: float) -> np.ndarray:
    """``[T]`` cos θ between the wind's direction of travel and ``bearing`` (deg).

    +1: the wind blows exactly along the bearing (from i toward j); −1: against it.
    NaN where the wind is missing or calm.
    """
    b = np.radians(bearing)
    with np.errstate(invalid="ignore", divide="ignore"):
        speed = np.hypot(u, v)
        out = (u * np.sin(b) + v * np.cos(b)) / speed
    return np.where(speed > 0, out, np.nan)


def alignment_class(cos: np.ndarray) -> np.ndarray:
    """int8 codes of :data:`ALIGNMENT_CLASSES`: 0 toward (θ ≤ 45°), 1 cross,
    2 away (θ ≥ 135°), −1 NaN; same shape as ``cos``."""
    out = np.where(cos >= ALIGNED_COS, 0, np.where(cos <= -ALIGNED_COS, 2, 1))
    return np.where(np.isnan(cos), -1, out).astype(np.int8)


def disagreement_class(
    u: np.ndarray,
    v: np.ndarray,
    prevailing_from_deg: float,
    edges_deg: Sequence[float] = DISAGREEMENT_EDGES_DEG,
) -> np.ndarray:
    """``[T]`` int8 class of the angle between the hourly wind and SIGEL's.

    Class k holds angles in (edges[k−1], edges[k]]; with the default edges 0 is
    ≤ 45°, 1 is 45–90° and 2 is above 90°. −1 where the wind or the prevailing
    direction is missing. Both directions are compared as directions *from*.
    """
    from_deg = (wind_to_deg(u, v) + HALF_CIRCLE_DEG) % FULL_CIRCLE_DEG
    angle = angle_between_deg(from_deg, prevailing_from_deg)
    out = np.digitize(angle, edges_deg, right=True)
    return np.where(np.isnan(angle), -1, out).astype(np.int8)


def speed_class(speed: np.ndarray, edges: Sequence[float]) -> np.ndarray:
    """int8 class of each speed against ``edges`` (e.g. terciles), −1 where NaN."""
    out = np.digitize(speed, edges)
    return np.where(np.isnan(speed), -1, out).astype(np.int8)


def with_bearing(pairs: pl.DataFrame, nodes: pl.DataFrame) -> pl.DataFrame:
    """``pairs`` (``i``, ``j``) with ``bearing_deg`` (initial bearing i → j) and
    ``prevailing_from_deg_j`` (j's SIGEL direction, the one ``09``'s upwind
    label uses). ``nodes``: ``index``, ``latitude``, ``longitude``,
    ``prevailing_from_deg``."""
    site = nodes.select("index", "latitude", "longitude", "prevailing_from_deg")
    return (
        pairs.join(site, left_on="i", right_on="index", how="left")
        .join(site, left_on="j", right_on="index", how="left", suffix="_j")
        .with_columns(
            bearing_deg(
                pl.col("latitude"),
                pl.col("longitude"),
                pl.col("latitude_j"),
                pl.col("longitude_j"),
            ).alias("bearing_deg")
        )
        .drop("latitude", "longitude", "latitude_j", "longitude_j")
        .drop("prevailing_from_deg")
    )


def source_alignment_classes(
    u: np.ndarray, v: np.ndarray, pairs: pl.DataFrame
) -> np.ndarray:
    """``[T, P]`` int8 alignment class of the **source's** hourly wind with the
    bearing source → target, one column per row of ``pairs`` (``i``,
    ``bearing_deg``). ``u``, ``v``: ``[T, N]`` m/s."""
    out = np.empty((u.shape[0], pairs.height), dtype=np.int8)
    for p, (i, bearing) in enumerate(pairs.select("i", "bearing_deg").iter_rows()):
        out[:, p] = alignment_class(alignment_cos(u[:, i], v[:, i], bearing))
    return out


def pair_mean_wind(
    u: np.ndarray, v: np.ndarray, i: int, j: int
) -> tuple[np.ndarray, np.ndarray]:
    """``[T]`` u and v averaged over the two groups (the wind between them).

    Components are averaged, never angles. NaN where either group lacks wind.
    """
    return (u[:, i] + u[:, j]) / 2, (v[:, i] + v[:, j]) / 2


def pair_disagreement_classes(
    u: np.ndarray, v: np.ndarray, pairs: pl.DataFrame
) -> np.ndarray:
    """``[T, P]`` int8 :func:`disagreement_class` of each pair's mean hourly wind
    against the target's SIGEL direction (``pairs``: ``i``, ``j``,
    ``prevailing_from_deg_j``).

    One class per *unordered* pair: a pair and its reverse, scored on the same
    hours, must get the same classes, so the class uses both groups' wind and the
    caller passes the forward pair's SIGEL direction to both.
    """
    out = np.empty((u.shape[0], pairs.height), dtype=np.int8)
    rows = pairs.select("i", "j", "prevailing_from_deg_j").iter_rows()
    for p, (i, j, prevailing) in enumerate(rows):
        pu, pv = pair_mean_wind(u, v, i, j)
        prevailing = np.nan if prevailing is None else prevailing
        out[:, p] = disagreement_class(pu, pv, prevailing)
    return out


def pair_wind_classes(u: np.ndarray, v: np.ndarray, pairs: pl.DataFrame) -> np.ndarray:
    """``[T, P]`` int8 alignment class of each pair's mean hourly wind with the
    bearing i → j: 0 when i is upwind of j this hour, 2 when j is upwind of i."""
    out = np.empty((u.shape[0], pairs.height), dtype=np.int8)
    rows = pairs.select("i", "j", "bearing_deg").iter_rows()
    for p, (i, j, bearing) in enumerate(rows):
        pu, pv = pair_mean_wind(u, v, i, j)
        out[:, p] = alignment_class(alignment_cos(pu, pv, bearing))
    return out


# --- lagged correlation by class of hours -----------------------------------------


def class_lagged_correlation(
    xi: np.ndarray,
    xj: np.ndarray,
    classes: np.ndarray,
    n_classes: int,
    max_lag: int,
    min_count: int = MIN_CLASS_HOURS,
) -> tuple[np.ndarray, np.ndarray]:
    """Correlation of ``xi[t]`` with ``xj[t + k]`` over the hours t of each class.

    The class is read at t, the source's hour (the forecast origin), whatever holds
    at t + k: an edge can only be chosen from what is known at the origin.

    Args:
        xi, xj: ``[T]`` anomalies of source and target, NaN where missing.
        classes: ``[T]`` int class of each hour, −1 to leave the hour out.
        n_classes: number of classes C.
        max_lag: K; lags −K…K.
        min_count: fewer common hours than this give NaN.

    Returns:
        ``corr`` ``[C, 2K + 1]`` (entry ``[c, k + K]``; positive k: i leads j) and
        ``hours`` ``[C]``, the hours of each class at lag 0.
    """
    t = len(xi)
    corr = np.full((n_classes, 2 * max_lag + 1), np.nan)
    hours = np.zeros(n_classes, dtype=np.int64)
    for k in range(-max_lag, max_lag + 1):
        lo, hi = max(0, -k), min(t, t - k)
        a, b, c = xi[lo:hi], xj[lo + k : hi + k], classes[lo:hi]
        keep = ~(np.isnan(a) | np.isnan(b)) & (c >= 0)
        a, b, c = a[keep], b[keep], c[keep]
        n = np.bincount(c, minlength=n_classes).astype(np.float64)
        sa = np.bincount(c, a, n_classes)
        sb = np.bincount(c, b, n_classes)
        saa = np.bincount(c, a * a, n_classes)
        sbb = np.bincount(c, b * b, n_classes)
        sab = np.bincount(c, a * b, n_classes)
        with np.errstate(invalid="ignore", divide="ignore"):
            cov = sab - sa * sb / n
            var = (saa - sa**2 / n) * (sbb - sb**2 / n)
            r = cov / np.sqrt(var)
        corr[:, k + max_lag] = np.where((n >= min_count) & (var > 0), r, np.nan)
        if k == 0:
            hours = n.astype(np.int64)

    return corr, hours


def refined_peak(corr: np.ndarray, max_lag: int) -> tuple[np.ndarray, np.ndarray]:
    """Lag (h, fractional) and value of the highest correlation along the last axis.

    A parabola through the best whole-hour lag and its two neighbours places the
    peak between hours: ``09``'s whole-hour lags sit on flat peaks, and a delay of
    a few hours over 100–450 km needs sub-hour precision to be regressed. At the
    edge of the lag range, or on a flat top, the whole-hour lag is kept.

    Args:
        corr: ``[..., 2K + 1]``.

    Returns:
        ``(lag, peak)``, each ``corr.shape[:-1]``; NaN where every lag is NaN.
    """
    filled = np.nan_to_num(corr, nan=-np.inf)
    best = np.argmax(filled, axis=-1)
    peak = np.take_along_axis(corr, best[..., None], axis=-1)[..., 0]
    left = np.take_along_axis(corr, np.clip(best - 1, 0, None)[..., None], -1)[..., 0]
    right = np.take_along_axis(
        corr, np.clip(best + 1, None, corr.shape[-1] - 1)[..., None], -1
    )[..., 0]
    curvature = left - 2 * peak + right
    inside = (best > 0) & (best < corr.shape[-1] - 1) & (curvature < 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        shift = np.where(inside, 0.5 * (left - right) / curvature, 0.0)
    shift = np.nan_to_num(np.clip(shift, -0.5, 0.5))
    lag = best - max_lag + shift

    return np.where(np.isnan(peak), np.nan, lag), peak


def lead_asymmetry(
    corr: np.ndarray, max_lag: int, window: int = LEAD_WINDOW_H
) -> np.ndarray:
    """Mean correlation at lags 1…window minus at −window…−1 (last axis).

    Positive: the source's past matches the target's future better than the
    reverse, i.e. the source leads. Less sensitive than the peak's lag to a flat
    top. Shape ``corr.shape[:-1]``.
    """
    window = min(window, max_lag)
    ahead = corr[..., max_lag + 1 : max_lag + window + 1]
    behind = corr[..., max_lag - window : max_lag]
    return ahead.mean(axis=-1) - behind.mean(axis=-1)


def class_correlation_table(
    x: np.ndarray,
    pairs: pl.DataFrame,
    classes: np.ndarray,
    labels: Sequence[str],
    max_lag: int,
    min_count: int = MIN_CLASS_HOURS,
) -> pl.DataFrame:
    """Lagged correlation of every pair on the hours of each class.

    Args:
        x: ``[T, N]`` anomalies.
        pairs: ``i``, ``j`` and any columns to keep.
        classes: ``[T, P]`` class codes, one column per row of ``pairs``.
        labels: the C class names.

    Returns:
        One row per pair and class: ``pairs``' columns, ``hour_class``, ``hours``,
        ``r0``, ``peak``, ``lag_h`` (refined; positive: i leads) and
        ``lead_asymmetry``.
    """
    n = len(labels)
    rows = []
    for p, (i, j) in enumerate(pairs.select("i", "j").iter_rows()):
        corr, hours = class_lagged_correlation(
            x[:, i], x[:, j], classes[:, p], n, max_lag, min_count
        )
        lag, peak = refined_peak(corr, max_lag)
        asym = lead_asymmetry(corr, max_lag)
        for c in range(n):
            rows.append(
                {
                    "row": p,
                    "hour_class": labels[c],
                    "hours": int(hours[c]),
                    "r0": corr[c, max_lag],
                    "peak": peak[c],
                    "lag_h": lag[c],
                    "lead_asymmetry": asym[c],
                }
            )
    logger.info("class correlations: %d pairs × %d classes", pairs.height, n)

    stats = pl.DataFrame(rows).with_columns(
        pl.col("hour_class").cast(pl.Enum(list(labels)))
    )
    return (
        pairs.with_row_index("row")
        .with_columns(pl.col("row").cast(pl.Int64))
        .join(stats, on="row")
        .drop("row")
    )


# --- held-out gain by class of hours ----------------------------------------------


@dataclass(frozen=True)
class CrossFitSetup:
    """Predictors and folds of a class-split gain comparison.

    ``own_lags`` / ``cross_lags``: hours back of the target's and the source's
    anomaly (0 = the forecast origin), as in ``09``. ``folds``: contiguous blocks
    of train; each is scored by models fitted on the others, so every train hour
    is scored once. Rare classes need that: a single 1/3 holdout (``09``) leaves a
    few hundred hours of the rarest one.
    """

    own_lags: tuple[int, ...]
    cross_lags: tuple[int, ...]
    folds: int


SUM_FIELDS = ("n", "sum_y", "sum_yy", "sse_own", "sse_full")
VARIANTS = ("pooled", "conditioned")


def block_folds(t: int, k: int) -> np.ndarray:
    """``[t]`` fold 0…k−1 of each hour, in k contiguous blocks."""
    return np.minimum(np.arange(t) * k // t, k - 1)


def with_class_terms(
    features: np.ndarray, classes: np.ndarray, n_classes: int
) -> np.ndarray:
    """``features`` plus, for each class but the first, a dummy and every feature
    times it: each class gets its own intercept and coefficients.

    This is the linear form of an edge gated by the hourly class: the source's
    coefficients may differ (or vanish) by class. ``features`` ``[R, F]``,
    ``classes`` ``[R]``; returns ``[R, F + (C − 1)(F + 1)]``.
    """
    blocks = [features]
    for c in range(1, n_classes):
        d = (classes == c).astype(np.float64)[:, None]
        blocks += [d, features * d]
    return np.hstack(blocks)


def _least_squares(
    a: np.ndarray, y: np.ndarray, fit: np.ndarray, score: np.ndarray
) -> np.ndarray:
    """Predictions on ``score`` rows of y ~ 1 + a fitted on ``fit`` rows.

    ``lstsq`` returns the minimum-norm solution, so a class absent from the fit
    rows (an all-zero column) gets zero coefficients instead of failing.
    """
    design = np.column_stack([np.ones(len(a)), a])
    coef, *_ = np.linalg.lstsq(design[fit], y[fit], rcond=None)
    return design[score] @ coef


def cross_fitted_sums(
    x: np.ndarray,
    i: int,
    j: int,
    horizon: int,
    classes: np.ndarray,
    n_classes: int,
    setup: CrossFitSetup,
) -> dict[str, np.ndarray]:
    """Per-day sums of the own and full models' held-out errors, by class.

    Target ``x[t + horizon, j]``; own model: j's anomalies at ``own_lags``; full:
    plus i's at ``cross_lags``. Only data up to the origin t enter (no leakage
    within the pair). Each fold is scored by models fitted on the other folds,
    leaving out of the fit the ``horizon`` hours before the fold (their targets
    lie inside it) and the ``max(lag)`` hours after it (their predictors do).

    Variants: ``pooled`` fits one model on every hour, as ``09`` did, and scores
    it per class; ``conditioned`` gives each class its own coefficients in both
    the own and the full model (:func:`with_class_terms`), so the gain is what the
    source adds when its use may depend on the hourly wind.

    Args:
        x: ``[T, N]`` anomalies.
        classes: ``[T]`` class of each origin hour (−1: left out).

    Returns:
        ``{variant: [C, D, 5]}``, D = ⌈T / 24⌉ days of the origin, fields
        :data:`SUM_FIELDS` (rows, Σy, Σy², SSE own, SSE full).
    """
    t = x.shape[0]
    target, own, cross = pair_design(x, i, j, horizon, setup)
    complete = ~(
        np.isnan(target) | np.isnan(own).any(axis=1) | np.isnan(cross).any(axis=1)
    ) & (classes >= 0)
    fold = block_folds(t, setup.folds)
    reach = max(*setup.own_lags, *setup.cross_lags)
    day = np.arange(t) // HOURS_PER_DAY
    n_days = int(day[-1]) + 1
    out = {v: np.zeros((n_classes, n_days, len(SUM_FIELDS))) for v in VARIANTS}

    # Rows outside ``complete`` may hold NaN; they are never fitted or scored.
    own, cross = np.nan_to_num(own), np.nan_to_num(cross)
    full = np.hstack([own, cross])
    designs = {
        "pooled": (own, full),
        "conditioned": (
            with_class_terms(own, classes, n_classes),
            with_class_terms(full, classes, n_classes),
        ),
    }

    for f in range(setup.folds):
        score = complete & (fold == f)
        fit = complete & fit_rows(fold, f, horizon, reach)
        if not score.any() or fit.sum() <= full.shape[1]:
            continue
        for variant, (a_own, a_full) in designs.items():
            p_own = _least_squares(a_own, target, fit, score)
            p_full = _least_squares(a_full, target, fit, score)
            _accumulate(
                out[variant], classes[score], day[score], target[score], p_own, p_full
            )

    return out


def pair_design(
    x: np.ndarray, i: int, j: int, horizon: int, setup: CrossFitSetup
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Target and predictors of one pair at one horizon, by origin hour t.

    Returns ``target`` ``[T]`` (``x[t + horizon, j]``), ``own`` ``[T, len(own_lags)]``
    (``x[t − k, j]``) and ``cross`` ``[T, len(cross_lags)]`` (``x[t − k, i]``);
    NaN where out of range. Predictors use only hours up to t (no leakage).
    """
    t = x.shape[0]
    target = np.full(t, np.nan)
    target[: t - horizon] = x[horizon:, j]
    own = np.column_stack([lagged(x[:, j], k) for k in setup.own_lags])
    cross = np.column_stack([lagged(x[:, i], k) for k in setup.cross_lags])
    return target, own, cross


def fit_rows(fold: np.ndarray, f: int, horizon: int, reach: int) -> np.ndarray:
    """``[T]`` bool: origins that may fit the models scoring fold ``f``.

    Outside the fold, minus the ``horizon`` origins before it (their targets lie
    inside it) and the ``reach`` origins after it (their lagged predictors do).
    """
    hour = np.arange(len(fold))
    inside = fold == f
    start, end = hour[inside][0], hour[inside][-1] + 1
    return ~inside & ~((hour >= start - horizon) & (hour < end + reach))


def _accumulate(
    sums: np.ndarray,
    cls: np.ndarray,
    day: np.ndarray,
    y: np.ndarray,
    p_own: np.ndarray,
    p_full: np.ndarray,
) -> None:
    """Add scored rows to ``sums`` ``[C, D, 5]`` in place, by class and day."""
    n_classes, n_days, _ = sums.shape
    cell = cls.astype(np.int64) * n_days + day
    size = n_classes * n_days
    for f, w in enumerate(
        (np.ones_like(y), y, y * y, (y - p_own) ** 2, (y - p_full) ** 2)
    ):
        sums[..., f] += np.bincount(cell, w, size).reshape(n_classes, n_days)


def gain_from_sums(sums: np.ndarray) -> dict[str, np.ndarray]:
    """Held-out R² of the own model and the gain of the full one, from sums.

    ``sums`` ``[..., D, 5]`` (:data:`SUM_FIELDS`) are summed over days; R² uses
    the scored rows' own mean (SST = Σy² − (Σy)²/n). Returns ``rows``,
    ``r2_own`` and ``gain`` (R² full − R² own), each ``sums.shape[:-2]``; NaN
    where no row was scored.
    """
    total = sums.sum(axis=-2, dtype=np.float64)
    n, sy, syy, sse_own, sse_full = np.moveaxis(total, -1, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        sst = syy - sy**2 / n
        r2_own = 1 - sse_own / sst
        gain = (sse_own - sse_full) / sst
    ok = (n > 0) & (sst > 0)
    return {
        "rows": n,
        "r2_own": np.where(ok, r2_own, np.nan),
        "gain": np.where(ok, gain, np.nan),
    }


def block_weights(
    n_days: int, n_boot: int, seed: int, block: int = BLOCK_DAYS
) -> np.ndarray:
    """``[B, D]`` how often each day enters each bootstrap resample.

    Days are resampled in contiguous blocks of ``block`` days, drawn with
    replacement until the original number of blocks is reached; every pair is
    resampled on the same days, so regional episodes shared by pairs stay whole.
    """
    rng = np.random.default_rng(seed)
    n_blocks = -(-n_days // block)
    block_of_day = np.arange(n_days) // block
    drawn = rng.integers(0, n_blocks, size=(n_boot, n_blocks))
    counts = np.stack([np.bincount(d, minlength=n_blocks) for d in drawn])
    return counts[:, block_of_day].astype(np.float64)


def bootstrap_gains(sums: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Gain of each resample: ``sums`` ``[..., D, 5]``, ``weights`` ``[B, D]`` →
    ``[B, ...]`` (:func:`gain_from_sums`'s ``gain`` on reweighted days)."""
    # One matrix product over days instead of an einsum: the arrays reach
    # [P, C, D, 5] with D ≈ 1,100 days, and BLAS keeps it to about a second.
    flat = np.moveaxis(sums, -2, 0).reshape(sums.shape[-2], -1).astype(np.float64)
    resampled = (weights @ flat).reshape(weights.shape[0], *sums.shape[:-2], -1)
    return gain_from_sums(resampled[..., None, :])["gain"]


def interval(samples: np.ndarray, level: float = 0.9) -> tuple[float, float]:
    """Central ``level`` percentile interval of ``samples`` (NaN ignored)."""
    tail = (1 - level) / 2 * 100
    lo, hi = np.nanpercentile(samples, [tail, 100 - tail])
    return float(lo), float(hi)


def pair_bootstrap(
    values: np.ndarray,
    n_boot: int,
    seed: int,
    level: float = 0.9,
    statistic: Callable[..., np.ndarray] = np.median,
) -> tuple[float, float, float]:
    """``statistic`` of ``values`` ``[P]`` (NaN dropped) and its percentile
    interval from resampling pairs. Pairs sharing a group are not independent, so
    the interval is a lower bound on the uncertainty."""
    values = values[~np.isnan(values)]
    if values.size == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(n_boot, values.size), replace=True)
    lo, hi = interval(statistic(draws, axis=1), level)
    return float(statistic(values)), lo, hi


def class_gain_sums(
    x: np.ndarray,
    pairs: pl.DataFrame,
    classes: np.ndarray,
    n_classes: int,
    horizons: Sequence[int],
    setup: CrossFitSetup,
) -> dict[tuple[int, str], np.ndarray]:
    """:func:`cross_fitted_sums` for every pair (``i``, ``j``) and horizon.

    ``classes`` ``[T, P]``, one column per row of ``pairs``. Returns
    ``{(horizon, variant): [P, C, D, 5]}``.
    """
    out: dict[tuple[int, str], list[np.ndarray]] = {
        (h, v): [] for h in horizons for v in VARIANTS
    }
    for p, (i, j) in enumerate(pairs.select("i", "j").iter_rows()):
        for h in horizons:
            sums = cross_fitted_sums(x, i, j, h, classes[:, p], n_classes, setup)
            for v in VARIANTS:
                out[(h, v)].append(sums[v])
    logger.info("class gains: %d pairs × %d horizons", pairs.height, len(horizons))

    # float32 halves the memory of [P, C, D, 5]; sums of a day's ≤ 24 rows keep
    # ample precision for R² differences of 1e-3.
    return {key: np.stack(arrays).astype(np.float32) for key, arrays in out.items()}


def with_all_hours(sums: np.ndarray) -> np.ndarray:
    """``[P, C, D, 5]`` → ``[P, C + 1, D, 5]``: a last class summing all classes.

    Sums are additive, so the last class scores every hour with the same fits.
    """
    return np.concatenate([sums, sums.sum(axis=1, keepdims=True)], axis=1)


def median_gain_table(
    sums: np.ndarray,
    groups: Sequence[str],
    labels: Sequence[str],
    weights: np.ndarray,
    min_rows: int = MIN_CLASS_HOURS,
    level: float = 0.9,
) -> pl.DataFrame:
    """Median held-out gain per group of pairs and class, with a day-block interval.

    Args:
        sums: ``[P, C, D, 5]`` from :func:`class_gain_sums`.
        groups: ``[P]`` label of each pair (e.g. its SIGEL direction class).
        labels: the C class names.
        weights: ``[B, D]`` from :func:`block_weights`.
        min_rows: a pair's class with fewer scored hours is left out.

    Returns:
        ``group``, ``hour_class``, ``pairs``, ``median_rows``, ``r2_own``,
        ``gain`` (median over pairs), ``gain_lo`` / ``gain_hi`` (the interval of
        that median over resampled day blocks) and ``positive_share``.
    """
    point = gain_from_sums(sums)
    boot = bootstrap_gains(sums, weights)
    enough = point["rows"] >= min_rows
    gain = np.where(enough, point["gain"], np.nan)
    boot = np.where(enough[None], boot, np.nan)
    groups = np.asarray(groups)

    rows = []
    for g in dict.fromkeys(groups):
        idx = groups == g
        for c, label in enumerate(labels):
            values = gain[idx, c]
            ok = ~np.isnan(values)
            if not ok.any():
                continue
            with np.errstate(invalid="ignore"):
                lo, hi = interval(np.nanmedian(boot[:, idx, c], axis=1), level)
            rows.append(
                {
                    "group": str(g),
                    "hour_class": label,
                    "pairs": int(ok.sum()),
                    "median_rows": float(np.median(point["rows"][idx, c][ok])),
                    "r2_own": float(np.nanmedian(point["r2_own"][idx, c][ok])),
                    "gain": float(np.median(values[ok])),
                    "gain_lo": lo,
                    "gain_hi": hi,
                    "positive_share": float((values[ok] > 0).mean()),
                }
            )
    return pl.DataFrame(rows)


def paired_difference_table(
    forward: np.ndarray,
    reverse: np.ndarray,
    labels: Sequence[str],
    weights: np.ndarray,
    min_rows: int = MIN_CLASS_HOURS,
    level: float = 0.9,
) -> pl.DataFrame:
    """Gain of each pair minus that of its reverse, on the same hours, by class.

    ``forward`` and ``reverse``: ``[P, C, D, 5]``, row p of one being row p of
    the other with source and target swapped, both split by the same classes.

    Returns per class: ``pairs``, ``median_rows``, ``forward`` and ``reverse``
    (median gains), ``difference`` (median of the per-pair differences) with
    ``difference_lo`` / ``difference_hi`` (day-block interval) and
    ``forward_higher_share``.
    """
    pf, pr = gain_from_sums(forward), gain_from_sums(reverse)
    bf, br = bootstrap_gains(forward, weights), bootstrap_gains(reverse, weights)
    enough = (pf["rows"] >= min_rows) & (pr["rows"] >= min_rows)

    rows = []
    for c, label in enumerate(labels):
        ok = enough[:, c] & ~np.isnan(pf["gain"][:, c] - pr["gain"][:, c])
        if not ok.any():
            continue
        diff = pf["gain"][ok, c] - pr["gain"][ok, c]
        with np.errstate(invalid="ignore"):
            lo, hi = interval(np.nanmedian(bf[:, ok, c] - br[:, ok, c], axis=1), level)
        rows.append(
            {
                "hour_class": label,
                "pairs": int(ok.sum()),
                "median_rows": float(np.median(pf["rows"][ok, c])),
                "forward": float(np.median(pf["gain"][ok, c])),
                "reverse": float(np.median(pr["gain"][ok, c])),
                "difference": float(np.median(diff)),
                "difference_lo": lo,
                "difference_hi": hi,
                "forward_higher_share": float((diff > 0).mean()),
            }
        )
    return pl.DataFrame(rows)


def class_summary(
    table: pl.DataFrame,
    by: Sequence[str],
    column: str,
    n_boot: int,
    seed: int,
    level: float = 0.9,
) -> pl.DataFrame:
    """Per ``by`` group of a :func:`class_correlation_table`: pairs with a value,
    median hours, median ``peak`` and ``lag_h``, and the median of ``column``
    with its pair-bootstrap interval (``<column>_lo`` / ``_hi``)."""
    rows = []
    for key, frame in table.group_by(*by, maintain_order=True):
        values = frame[column].to_numpy().astype(np.float64)
        median, lo, hi = pair_bootstrap(values, n_boot, seed, level)
        valid = frame.filter(pl.col(column).is_not_nan())
        rows.append(
            dict(zip(by, key, strict=True))
            | {
                "pairs": valid.height,
                "median_hours": valid["hours"].median(),
                "peak": valid["peak"].median(),
                "lag_h": valid["lag_h"].median(),
                column: median,
                f"{column}_lo": lo,
                f"{column}_hi": hi,
            }
        )
    return pl.DataFrame(rows).sort(*by)


# --- who leads: fixed against hourly direction ------------------------------------


LEADER_SUBSETS = ("all hours", "i upwind this hour", "j upwind this hour")


def leader_table(
    x: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    pairs: pl.DataFrame,
    max_lag: int,
    min_count: int = MIN_CLASS_HOURS,
) -> pl.DataFrame:
    """Which group of each unordered pair leads, on all hours and by hourly wind.

    ``pairs``: ordered pairs with ``i``, ``j``, ``distance_km``, ``bearing_deg``
    and ``upwind`` (:func:`scripts.eda.spatial_decay.pair_geometry`: i upwind of
    j by j's SIGEL direction, a half-plane rule). Each pair i < j is kept once.
    The leader is read from :func:`lead_asymmetry` (positive: i leads), less
    sensitive to a flat peak than the lag.

    Returns one row per pair and subset of :data:`LEADER_SUBSETS`: all hours, and
    the hours when the pair's mean wind blows from i to j (or from j to i) within
    45°. Columns ``i``, ``j``, ``distance_km``, ``subset``, ``hours``,
    ``asymmetry``; ``leader_upwind_sigel`` (the subset's leader is upwind of the
    other by SIGEL; null without a SIGEL direction); for the two hourly subsets,
    ``leader_upwind_hourly`` (the leader is the group upwind in those hours) and
    ``hourly_matches_sigel`` (that group is also the SIGEL-upwind one).
    """
    reverse = pairs.select(
        pl.col("j").alias("i"), pl.col("i").alias("j"), pl.col("upwind").alias("up_ji")
    )
    unordered = (
        pairs.filter(pl.col("i") < pl.col("j"))
        .join(reverse, on=["i", "j"], how="left", maintain_order="left")
        .select("i", "j", "distance_km", "bearing_deg", "upwind", "up_ji")
    )
    classes = pair_wind_classes(u, v, unordered)
    every_hour = np.zeros(x.shape[0], dtype=np.int8)

    rows = []
    for p, (i, j) in enumerate(unordered.select("i", "j").iter_rows()):
        corr_all, hours_all = class_lagged_correlation(
            x[:, i], x[:, j], every_hour, 1, max_lag, min_count
        )
        corr, hours = class_lagged_correlation(
            x[:, i], x[:, j], classes[:, p], len(ALIGNMENT_CLASSES), max_lag, min_count
        )
        asym = lead_asymmetry(corr, max_lag)
        # Class 0: wind from i toward j; class 2: from j toward i (alignment codes).
        for subset, n, a in (
            (LEADER_SUBSETS[0], hours_all[0], lead_asymmetry(corr_all, max_lag)[0]),
            (LEADER_SUBSETS[1], hours[0], asym[0]),
            (LEADER_SUBSETS[2], hours[2], asym[2]),
        ):
            rows.append({"row": p, "subset": subset, "hours": int(n), "asymmetry": a})

    i_leads = pl.col("asymmetry") > 0
    hourly_i = pl.col("subset") == LEADER_SUBSETS[1]
    hourly_j = pl.col("subset") == LEADER_SUBSETS[2]
    return (
        unordered.with_row_index("row")
        .with_columns(pl.col("row").cast(pl.Int64))
        .join(pl.DataFrame(rows).fill_nan(None), on="row", maintain_order="left")
        .with_columns(
            pl.when(i_leads)
            .then(pl.col("upwind"))
            # Not ``otherwise``: a null asymmetry (too few hours) has no leader.
            .when(~i_leads)
            .then(pl.col("up_ji"))
            .alias("leader_upwind_sigel"),
            pl.when(hourly_i)
            .then(i_leads)
            .when(hourly_j)
            .then(~i_leads)
            .alias("leader_upwind_hourly"),
            pl.when(hourly_i)
            .then(pl.col("upwind"))
            .when(hourly_j)
            .then(pl.col("up_ji"))
            .alias("hourly_matches_sigel"),
        )
        .select(
            "i",
            "j",
            "distance_km",
            "subset",
            "hours",
            "asymmetry",
            "leader_upwind_sigel",
            "leader_upwind_hourly",
            "hourly_matches_sigel",
        )
    )


def leader_summary(
    table: pl.DataFrame, n_boot: int, seed: int, level: float = 0.9
) -> pl.DataFrame:
    """How often the upwind group leads, from :func:`leader_table`.

    Rows: all hours judged by SIGEL; then the hourly subsets judged by the hourly
    wind, split by whether the hourly upwind group is also SIGEL's (``agrees``),
    is SIGEL's downwind group (``contradicts``: the hours where the two edge
    sources point opposite ways) or SIGEL has no direction. ``share`` is the
    share of (pair, subset) cells whose leader is the upwind group, with a
    pair-bootstrap interval; ``cells`` count those with enough hours.
    """
    hourly = pl.col("subset") != LEADER_SUBSETS[0]
    tests = {
        "all hours: SIGEL-upwind leads": (~hourly, "leader_upwind_sigel"),
        "hourly, agrees with SIGEL: hourly-upwind leads": (
            hourly & pl.col("hourly_matches_sigel"),
            "leader_upwind_hourly",
        ),
        "hourly, contradicts SIGEL: hourly-upwind leads": (
            hourly & ~pl.col("hourly_matches_sigel"),
            "leader_upwind_hourly",
        ),
        "hourly, no SIGEL direction: hourly-upwind leads": (
            hourly & pl.col("hourly_matches_sigel").is_null(),
            "leader_upwind_hourly",
        ),
        "hourly, every subset: hourly-upwind leads": (hourly, "leader_upwind_hourly"),
    }
    rows = []
    for name, (condition, column) in tests.items():
        cells = table.filter(condition).drop_nulls(column)
        values = cells[column].cast(pl.Float64).to_numpy()
        share, lo, hi = pair_bootstrap(values, n_boot, seed, level, np.mean)
        rows.append(
            {
                "test": name,
                "cells": cells.height,
                "median_hours": cells["hours"].median(),
                "share": share,
                "share_lo": lo,
                "share_hi": hi,
            }
        )
    return pl.DataFrame(rows)


# --- 850 hPa wind at the groups ---------------------------------------------------


def grid_coverage(nodes: pl.DataFrame, source: str) -> pl.DataFrame:
    """Which groups lie inside ``source``'s ERA5 grid: ``nodes`` (``GROUP``,
    ``latitude``, ``longitude``, ...) with a bool ``inside``."""
    grid = SOURCES[source].reader.grid
    cells = node_cells(nodes.drop_nulls(CELL_KEYS), GROUP, grid)
    return nodes.with_columns(
        pl.col(GROUP).is_in(cells[GROUP].implode()).alias("inside")
    )


def train_windows(end: datetime) -> list[Window]:
    """Silver's monthly windows (UTC labels) up to the train end label, inclusive."""
    last = end + HOUR
    return [
        Window(w.start, min(w.end, last))
        for w in month_windows(SilverConfig())
        if w.start < last
    ]


def interpolate_level(
    paths: DataPaths,
    source: str,
    nodes: pl.DataFrame,
    windows: Sequence[Window],
    wind: tuple[str, str] = ("u", "v"),
) -> pl.DataFrame:
    """Bilinear ``u`` and ``v`` of an ERA5 bronze grid at each group, per hour.

    The 4 cells around each group (silver's weights, :func:`node_cells`) are
    read one window (month) at a time, restricted to a box around the groups, so
    a 1.5-billion-row grid is never read whole. Components are interpolated,
    never angles (D-003). ERA5 is instantaneous at ``valid_time``, used as the
    silver label as ``node_weather_hour`` does.

    Returns ``GROUP``, ``TIME``, ``u``, ``v`` (m/s, Float64) for every hour where
    all 4 cells exist and are finite.
    """
    grid = SOURCES[source].reader.grid
    weights = node_cells(nodes.drop_nulls(CELL_KEYS), GROUP, grid).select(
        GROUP, *CELL_KEYS, "bilinear"
    )
    lat, lon = weights["latitude"], weights["longitude"]
    u, v = wind
    scan = LayerReader(paths).bronze(source, [ERA5_TIME, *CELL_KEYS, u, v])

    parts = []
    for window in windows:
        part = (
            scan.filter(
                window.contains(ERA5_TIME)
                & pl.col("latitude").is_between(lat.min(), lat.max())
                & pl.col("longitude").is_between(lon.min(), lon.max())
            )
            .join(weights.lazy(), on=CELL_KEYS)
            .group_by(GROUP, ERA5_TIME)
            .agg(
                (pl.col(u).cast(pl.Float64) * pl.col("bilinear")).sum().alias("u"),
                (pl.col(v).cast(pl.Float64) * pl.col("bilinear")).sum().alias("v"),
                pl.len().alias("cells"),
                pl.any_horizontal(pl.col(u).is_nan(), pl.col(v).is_nan())
                .any()
                .alias("nan"),
            )
            .collect(engine="streaming")
        )
        parts.append(part)
        logger.debug("%s %s: %d group-hours", source, window.start, part.height)

    frame = pl.concat(parts)
    kept = frame.filter((pl.col("cells") == CELLS_PER_POINT) & ~pl.col("nan"))
    logger.info(
        "%s at %d groups: %d group-hours, %d dropped (fewer than 4 cells or NaN)",
        source,
        weights[GROUP].n_unique(),
        kept.height,
        frame.height - kept.height,
    )
    return kept.select(
        GROUP,
        pl.col(ERA5_TIME).cast(pl.Datetime("us", "UTC")).alias(TIME),
        "u",
        "v",
    )


# --- lag against transport time ---------------------------------------------------


def regime_lags(
    x: np.ndarray, regime: np.ndarray, pairs: pl.DataFrame, max_lag: int
) -> dict[int, np.ndarray]:
    """Refined best lag of every pair on the source hours of each regime.

    ``x`` ``[T, N]`` anomalies; ``regime`` ``[T]`` int (−1 left out), e.g.
    :func:`scripts.eda.spatial_decay.speed_terciles`. Returns ``{k: [P]}`` lags
    (h; positive: i leads), ``pairs``' order.
    """
    i, j = pairs["i"].to_numpy(), pairs["j"].to_numpy()
    out = {}
    for k in np.unique(regime[regime >= 0]):
        corr = lagged_correlations(x, max_lag, source_hours=regime == k)
        lag, _ = refined_peak(np.moveaxis(corr, 0, -1), max_lag)
        out[int(k)] = lag[i, j]
    return out


def pair_mean_speed_kmh(
    speed: np.ndarray, pairs: pl.DataFrame, hours: np.ndarray
) -> np.ndarray:
    """``[P]`` mean speed (km/h) of the two groups over the source's ``hours``.

    ``speed`` ``[T, N]`` m/s; ``hours`` ``[T]`` bool (the hours the pair's lag was
    measured on). The pair mean stands for the wind along the path between them.
    """
    i, j = pairs["i"].to_numpy(), pairs["j"].to_numpy()
    both = (speed[:, i] + speed[:, j]) / 2
    with np.errstate(invalid="ignore"):
        return np.nanmean(np.where(hours[:, None], both, np.nan), axis=0) * KMH_PER_MS


def lag_fit(lag: np.ndarray, tau: np.ndarray, phase: np.ndarray) -> dict[str, float]:
    """How well a transport time explains the measured lags.

    ``lag``: ``[P]`` best lag (h; positive: source leads); ``tau``: ``[P]`` signed
    along-wind distance / speed (h; positive: source upwind); ``phase``: ``[P]``
    hours between the two groups' daily peaks (``09``'s control for the daily
    cycle). Fits ``lag = a + b·τ + c·phase`` by least squares.

    Returns ``pairs``, ``slope`` b (1 if the speed is the transport speed),
    ``intercept_h``, ``h_per_phase_hour``, ``r2`` (of the fit), ``r2_tau_only``
    (``lag = a + b·τ``) and ``rmse_identity_h`` (RMSE of ``lag = τ`` with no free
    parameter).
    """
    ok = ~(np.isnan(lag) | np.isnan(tau) | np.isnan(phase))
    lag, tau, phase = lag[ok], tau[ok], phase[ok]
    out: dict[str, float] = {"pairs": float(ok.sum())}
    sst = np.sum((lag - lag.mean()) ** 2)

    a = np.column_stack([np.ones(len(lag)), tau, phase])
    coef, *_ = np.linalg.lstsq(a, lag, rcond=None)
    out |= {
        "slope": coef[1],
        "intercept_h": coef[0],
        "h_per_phase_hour": coef[2],
        "r2": 1 - np.sum((lag - a @ coef) ** 2) / sst,
    }
    a1 = a[:, :2]
    coef1, *_ = np.linalg.lstsq(a1, lag, rcond=None)
    out["r2_tau_only"] = 1 - np.sum((lag - a1 @ coef1) ** 2) / sst
    out["rmse_identity_h"] = float(np.sqrt(np.mean((lag - tau) ** 2)))

    return out


def bootstrap_fit_difference(
    lag: np.ndarray,
    tau_a: np.ndarray,
    tau_b: np.ndarray,
    phase: np.ndarray,
    n_boot: int,
    seed: int,
    field: str = "r2",
) -> np.ndarray:
    """``[B]`` difference ``lag_fit(τ_a)[field] − lag_fit(τ_b)[field]`` over
    resamples of pairs (the same pairs for both levels in each resample)."""
    rng = np.random.default_rng(seed)
    p = len(lag)
    out = np.empty(n_boot)
    for b in range(n_boot):
        k = rng.integers(0, p, p)
        out[b] = (
            lag_fit(lag[k], tau_a[k], phase[k])[field]
            - lag_fit(lag[k], tau_b[k], phase[k])[field]
        )
    return out
