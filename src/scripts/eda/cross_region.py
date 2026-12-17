"""Does one region help forecast the other? (``16_cross_region``)

The edge builders link northeast and South groups 1,600–3,000+ km apart. ``07`` §2
found their same-hour anomaly correlation about 0 beyond 1,600 km, but tested no
lead and no forecast gain. Two tests here, on train only (D-031):

1. **Lagged correlation, with a shift null.** The correlation of one region's
   anomaly at t with the other's at t + ℓ, for leads up to a few days in both
   directions, against a null made by shifting one series by whole weeks.
   Whole weeks keep each series' autocorrelation and hour of day, and break only
   the alignment between the regions.
2. **Nested ridge gain.** ``13``'s linear ceiling for a target group (own lags plus
   every other group of its region) against the same model with every group of the
   other region added. Errors are kept per day, so the held-out gain can get a
   weekly-block bootstrap interval (as ``14``).

Matrices are ``[T, N]`` (hours × groups), anomalies from each group's month ×
local-hour climatology, NaN where a value is missing. Row t of a design holds only
what is known at origin t.
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime

import numpy as np
import polars as pl
import scipy.fft

from scripts.eda import graph_ceiling as gc
from scripts.eda import spatial_decay as sd
from scripts.eda.hourly_direction import HOURS_PER_DAY
from scripts.silver.nodes import GROUP
from scripts.utils.paths import DataPaths

logger = logging.getLogger(__name__)

HOURS_PER_WEEK = 7 * HOURS_PER_DAY
# Null shifts stay at least this many weeks from the true alignment, on both sides of
# the circle. The anomaly autocorrelation is 0.05 at one week (``07`` finding 3), so
# four weeks leave no trace of the true alignment in the shifted series.
MIN_SHIFT_WEEKS = 4
# Fewer common hours than this give no correlation (standard error ≈ 0.08 at r ≈ 0).
MIN_COMMON_HOURS = 168
# Models of the nested sweep:
# - own history (least squares);
# - plus every other group of the target's region (``13``'s ridge, one penalty);
# - plus every group of the other region, with **its own** penalty chosen by
#   cross-validation while the in-region sources keep the in-region model's penalty.
#   The main test: the cross block can be shrunk to nothing, so the in-region model
#   is one member of this family and the gain measures only what the other region
#   carries;
# - the same, with one penalty for both blocks (``13``'s form, a sensitivity: many
#   uninformative columns raise the shared penalty and shrink the useful ones too);
# - the other region alone over own history (a diagnostic: does it carry anything
#   that the target's region might already hold?).
OWN, IN_REGION, BOTH, BOTH_SHARED, CROSS_ONLY = (
    "own",
    "in_region",
    "in_region+cross",
    "in_region+cross (shared penalty)",
    "cross_only",
)
MODELS = (OWN, IN_REGION, BOTH, BOTH_SHARED, CROSS_ONLY)
SUM_FIELDS = ("n", "sum_y", "sum_yy", *(f"sse_{m}" for m in MODELS))
# Gains reported: (name, better model, reference model).
CROSS_ADDED = "cross added to in-region"
COMPARISONS = (
    ("in-region over own", IN_REGION, OWN),
    (CROSS_ADDED, BOTH, IN_REGION),
    ("cross added, shared penalty", BOTH_SHARED, IN_REGION),
    ("cross alone over own", CROSS_ONLY, OWN),
)
# Penalties of the cross block alone: ``13``'s grid extended two decades up, so the
# block can be shrunk to effectively zero (13's top shrinks ~65 standardised columns
# hard but not to nothing).
CROSS_ALPHAS = tuple(float(a) for a in np.logspace(-4, 4, 17))


# --- loading --------------------------------------------------------------------------


def two_region_matrices(
    paths: DataPaths, regions: Sequence[str], end: datetime
) -> tuple[pl.DataFrame, pl.Series, np.ndarray]:
    """Positioned groups of ``regions`` and their training target over train.

    Returns ``nodes`` (``index`` = matrix column, ``stable_group``, ``region``,
    ``state``, ``latitude``, ``longitude``, ``prevailing_from_deg``; groups without
    a train target dropped), the hour labels ``[T]`` and ``cf`` ``[T, N]``
    (``target_capacity_factor_train``, available power, so curtailment stays out).
    """
    nodes = pl.concat(
        [
            sd.northeast_nodes(paths, region).with_columns(
                pl.lit(region).alias("region")
            )
            for region in regions
        ]
    )
    times, raw = sd.train_matrices(paths, nodes[GROUP].to_list(), end)
    nodes, raw = sd.drop_inactive(nodes, {"cf": raw["cf"]})
    logger.info(
        "groups by region: %s",
        dict(nodes.group_by("region").len().sort("region").iter_rows()),
    )

    return nodes, times, raw["cf"]


def regional_index(x: np.ndarray, members: np.ndarray) -> np.ndarray:
    """``[T]`` mean anomaly over the ``members`` columns (``[N]`` bool) present each
    hour; NaN where none is. One series per region: its common signal, with each
    group's local noise averaged down."""
    block = x[:, members]
    present = np.isfinite(block).sum(axis=1)
    total = np.nansum(block, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(present > 0, total / present, np.nan)


def trailing_mean(x: np.ndarray, window: int) -> np.ndarray:
    """``[T]`` mean of ``x`` over hours t − window + 1 … t (only the past: a value at t
    is known at t), NaN where fewer than half the window has values."""
    valid = np.isfinite(x)
    sums = np.concatenate([[0.0], np.cumsum(np.where(valid, x, 0.0))])
    counts = np.concatenate([[0], np.cumsum(valid)])
    out = np.full(x.shape, np.nan)
    end = np.arange(window, len(x) + 1)
    n = counts[end] - counts[end - window]
    with np.errstate(invalid="ignore", divide="ignore"):
        out[window - 1 :] = np.where(
            2 * n >= window, (sums[end] - sums[end - window]) / n, np.nan
        )

    return out


def shift_columns(x: np.ndarray, columns: np.ndarray, hours: int) -> np.ndarray:
    """Copy of ``x`` ``[T, N]`` with ``columns`` (``[N]`` bool) shifted circularly by
    ``hours``: a placebo that keeps those series whole and breaks only their
    alignment with the rest. ``hours`` must be whole weeks and T whole days, so every
    value keeps its hour of day (the daily cycle cannot pass for a signal)."""
    if hours % HOURS_PER_WEEK or x.shape[0] % HOURS_PER_DAY:
        raise ValueError(f"shift {hours} h on {x.shape[0]} h is not whole weeks/days")
    out = x.copy()
    out[:, columns] = np.roll(x[:, columns], hours, axis=0)

    return out


# --- lagged correlation with a circular-shift null ------------------------------------


def circular_period(t: int, max_lag: int, block: int = HOURS_PER_WEEK) -> int:
    """Smallest multiple of ``block`` that is at least ``t + max_lag`` hours.

    Padding the series with ``max_lag`` missing hours keeps every lag up to
    ``max_lag`` free of wrapped pairs; a whole number of weeks keeps the hour of day
    of a shifted series."""
    return -(-(t + max_lag) // block) * block


def circular_correlation(
    x: np.ndarray, y: np.ndarray, period: int, min_hours: int = MIN_COMMON_HOURS
) -> np.ndarray:
    """Correlation of ``x[t, a]`` with ``y[(t + τ) mod P, b]`` for every lag τ.

    Both series are padded with missing hours to ``P = period`` and wrapped on a
    circle. Over the hours where both exist, every sum the Pearson correlation needs
    (count, Σx, Σy, Σx², Σy², Σxy) is a circular cross-correlation of the zero-filled
    values and masks, computed with FFTs. With ``P ≥ T + |τ|`` no pair wraps, so
    lag τ is the ordinary lagged correlation; lag τ + s is the correlation after
    shifting y by s hours (the null of :func:`lags_and_null`).

    Args:
        x: ``[T, A]``; y: ``[T, B]``, NaN where missing.
        period: P ≥ T.
        min_hours: fewer common hours than this give NaN.

    Returns:
        ``[A, B, P]`` float32; entry ``[a, b, τ]`` (τ taken mod P: lag −1 is index
        P − 1). Positive τ: x leads y.
    """
    t = x.shape[0]
    if period < t:
        raise ValueError(f"period {period} is shorter than the series ({t})")

    def spectra(m: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        valid = np.isfinite(m)
        # Centred for numerical stability: Σx² − (Σx)²/n loses digits otherwise.
        centred = np.where(valid, m - np.nanmean(m, axis=0), 0.0)
        padded = np.zeros((period, m.shape[1], 3))
        padded[:t, :, 0] = valid
        padded[:t, :, 1] = centred
        padded[:t, :, 2] = centred**2
        return tuple(scipy.fft.rfft(padded[..., k], axis=0) for k in range(3))

    fx_mask, fx, fxx = spectra(x)
    fy_mask, fy, fyy = spectra(y)
    out = np.full((x.shape[1], y.shape[1], period), np.nan, dtype=np.float32)

    def cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        # Σ_t a[t] b[t + τ] for every τ: the conjugate of a's spectrum times b's.
        return scipy.fft.irfft(np.conj(a)[:, None] * b, n=period, axis=0)

    for a in range(x.shape[1]):
        n = np.rint(cross(fx_mask[:, a], fy_mask))
        sx = cross(fx[:, a], fy_mask)
        sxx = cross(fxx[:, a], fy_mask)
        sy = cross(fx_mask[:, a], fy)
        syy = cross(fx_mask[:, a], fyy)
        sxy = cross(fx[:, a], fy)
        with np.errstate(invalid="ignore", divide="ignore"):
            cov = sxy - sx * sy / n
            var = (sxx - sx**2 / n) * (syy - sy**2 / n)
            r = cov / np.sqrt(var)
        ok = (n >= min_hours) & (var > 0)
        out[a] = np.where(ok, r, np.nan).T

    return out


def null_shifts(
    period: int, block: int = HOURS_PER_WEEK, min_blocks: int = MIN_SHIFT_WEEKS
) -> np.ndarray:
    """``[K]`` shifts (hours) of the null: whole blocks, at least ``min_blocks`` from
    the true alignment on either side of the circle."""
    n_blocks = period // block
    return np.arange(min_blocks, n_blocks - min_blocks + 1) * block


def lags_and_null(
    r: np.ndarray, max_lag: int, shifts: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Observed lags and their null from :func:`circular_correlation`'s output.

    Args:
        r: ``[..., P]``.
        shifts: ``[K]`` hours (:func:`null_shifts`).

    Returns:
        ``observed`` ``[..., 2L + 1]`` (lags −L…L, L = ``max_lag``) and ``null``
        ``[..., K, 2L + 1]``: the same lags with y shifted by each of ``shifts``.
    """
    period = r.shape[-1]
    lags = np.arange(-max_lag, max_lag + 1)
    observed = r[..., lags % period]
    null = r[..., (shifts[:, None] + lags[None, :]) % period]

    return observed, null


def lead_table(
    observed: np.ndarray,
    null: np.ndarray,
    max_lag: int,
    leaders: tuple[str, str],
    level: float = 0.9,
) -> pl.DataFrame:
    """One row per leader and lead ℓ = 0…L.

    ``observed`` ``[2L + 1]`` and ``null`` ``[K, 2L + 1]`` from :func:`lags_and_null`
    (x the first of ``leaders``: positive lags are x leading). Columns: ``leader``,
    ``lead_h``, ``r``, ``null_lo`` / ``null_hi`` (central ``level`` interval of the
    null at that lead), ``p_value`` (two-sided: share of shifts with |r| at least the
    observed, counting the observed alignment as one of them). A lead with no
    observed correlation has no p-value, and one with no finite shift has neither
    p-value nor interval (NaN).
    """
    tail = (1 - level) / 2
    rows = []
    for sign, leader in zip((1, -1), leaders, strict=True):
        for lead in range(max_lag + 1):
            k = max_lag + sign * lead
            obs, nul = observed[k], null[:, k]
            nul = nul[np.isfinite(nul)]
            lo, hi, p_value = np.nan, np.nan, np.nan
            if nul.size:
                lo, hi = np.quantile(nul, [tail, 1 - tail])
                # |nul| >= |NaN| is never true, which would give the smallest p.
                if np.isfinite(obs):
                    exceed = int((np.abs(nul) >= abs(obs)).sum())
                    p_value = (1 + exceed) / (1 + nul.size)
            rows.append(
                {
                    "leader": leader,
                    "lead_h": lead,
                    "r": float(obs),
                    "null_lo": float(lo),
                    "null_hi": float(hi),
                    "p_value": float(p_value),
                }
            )

    return pl.DataFrame(rows)


def max_lead_test(
    observed: np.ndarray, null: np.ndarray, max_lag: int, leaders: tuple[str, str]
) -> pl.DataFrame:
    """The largest |r| over leads 0…L in each direction against the same maximum
    under every null shift: a test over all leads at once, so picking the best of 73
    leads is not mistaken for a signal.

    Inputs as :func:`lead_table`, with any leading axes (e.g. pairs): ``observed``
    ``[..., 2L + 1]``, ``null`` ``[..., K, 2L + 1]``. Columns ``leader``,
    ``max_abs_r``, ``lead_h`` (where it is), ``r_at_max`` (its signed value),
    ``null_q95`` (95th percentile of the null maximum) and ``p_value``; with leading
    axes, one row per leader and element (flattened, C order), plus ``element``.
    A shift with too few common hours is NaN and left out of the null. An element
    with no observed correlation has NaN ``max_abs_r`` and ``p_value`` and a null
    ``lead_h``; one with no finite shift has NaN ``null_q95`` and ``p_value``.
    """
    rows = []
    for sign, leader in zip((1, -1), leaders, strict=True):
        cols = max_lag + sign * np.arange(max_lag + 1)
        signed = observed[..., cols]
        obs = np.nan_to_num(np.abs(signed), nan=-1.0)
        with warnings.catch_warnings():
            # An element whose every value is NaN (too few common hours) stays NaN.
            warnings.simplefilter("ignore", RuntimeWarning)
            nul = np.nanmax(np.abs(null[..., cols]), axis=-1)
            q95 = np.nanquantile(nul, 0.95, axis=-1)
        where = np.argmax(obs, axis=-1)
        best = np.take_along_axis(obs, where[..., None], axis=-1)[..., 0]
        at_max = np.take_along_axis(signed, where[..., None], axis=-1)[..., 0]
        exceed = (nul >= best[..., None]).sum(axis=-1)
        n_null = np.isfinite(nul).sum(axis=-1)
        p = (1 + exceed) / (1 + n_null)
        # With no finite shift the +1 terms alone would give p = 1/1, a test that
        # was never run reported as "not significant", so p is NaN like lead_table's.
        no_observed = best < 0
        columns = zip(
            np.ravel(np.where(no_observed, np.nan, best)),
            np.ravel(where),
            np.ravel(no_observed),
            np.ravel(at_max),
            np.ravel(q95),
            np.ravel(np.where(no_observed | (n_null == 0), np.nan, p)),
            strict=True,
        )
        for e, (m, lead, empty, r_max, q, pv) in enumerate(columns):
            rows.append(
                {
                    "leader": leader,
                    "element": e,
                    "max_abs_r": float(m),
                    # argmax of an all-NaN element is index 0, not a lead.
                    "lead_h": None if empty else int(lead),
                    "r_at_max": float(r_max),
                    "null_q95": float(q),
                    "p_value": float(pv),
                }
            )
    # lead_h can be null in every row inspected, which polars would type as Null.
    out = pl.DataFrame(rows, schema_overrides={"lead_h": pl.Int64})

    return out.drop("element") if observed.ndim == 1 else out


def pair_median_by_lag(r: np.ndarray, groups: np.ndarray | None = None) -> np.ndarray:
    """Median over pairs of ``r`` ``[A, B, P]`` at every lag: ``[P]``, or ``[G, P]``
    by the label of the second axis (``groups`` ``[B]``, G distinct labels in sorted
    order)."""
    if groups is None:
        return np.nanmedian(r.reshape(-1, r.shape[-1]), axis=0)
    return np.stack(
        [
            np.nanmedian(r[:, groups == g].reshape(-1, r.shape[-1]), axis=0)
            for g in np.unique(groups)
        ]
    )


# --- nested ridge gain ----------------------------------------------------------------


@dataclass(frozen=True)
class NestedSetup:
    """``13``'s predictors and split, at several horizons.

    ``own_lags`` / ``cross_lags``: hours back of the target's and each source's
    anomaly (0 = the origin). ``split``: share of the hours, from the start, that fit;
    the rest scores, from h hours after the cut. ``horizons``: hours ahead.
    """

    own_lags: tuple[int, ...]
    cross_lags: tuple[int, ...]
    split: float
    horizons: tuple[int, ...]


def target_design(
    x: np.ndarray, target: int, sources: Sequence[int], setup: NestedSetup
) -> gc.Design:
    """``13``'s design for one target: intercept, the target's own lags (a missing one
    drops the row), each source's lags (missing → 0, the anomaly mean), every
    non-intercept column standardised on the fit rows."""
    own = [gc.Channel("cf", x, setup.own_lags, fill=False)]
    src = [gc.Channel("cf", x, setup.cross_lags, fill=True)]
    design = gc.design_matrix(own, src, target, sources)
    cut = int(x.shape[0] * setup.split)
    gc.standardise(design, design.valid & (np.arange(x.shape[0]) < cut))

    return design


def ridge_paths(
    m: gc.Moments,
    own: np.ndarray,
    src: np.ndarray,
    alphas: Sequence[float],
    fixed: np.ndarray | None = None,
    fixed_alpha: float = 0.0,
) -> np.ndarray:
    """Ridge coefficients ``[F, A, H]`` for each penalty and each of H target columns.

    As ``gc.ridge_path`` (own columns unpenalised, ``alpha · n · ‖b_src‖²``), with
    ``m.xy`` ``[F, H]``: one eigendecomposition of the sources' residual Gram serves
    every penalty and every horizon. ``gc.partial_out`` only multiplies by ``xy``, so
    it takes one column per horizon as it is.

    ``fixed`` (``[F]`` bool): columns with a fixed penalty ``fixed_alpha · n``, not
    on the path. Adding it to their diagonal and partialling them out with the own
    columns solves the two-penalty problem exactly (block elimination).
    """
    if fixed is not None and fixed.any():
        xx = m.xx.copy()
        index = np.flatnonzero(fixed)
        xx[index, index] += fixed_alpha * m.n
        m = replace(m, xx=xx)
        own = own | fixed
    gram_src, xy, b, c = gc.partial_out(m, own, src)
    out = np.zeros((m.xx.shape[0], len(alphas), xy.shape[1]))
    if not src.any():
        out[own] = c[:, None, :]
        return out

    lam, vec = np.linalg.eigh(gram_src)
    shrink = 1 / (np.maximum(lam, 0)[:, None] + np.asarray(alphas)[None, :] * m.n)
    z = vec.T @ xy
    beta = np.einsum("sk,ka,kh->sah", vec, shrink, z, optimize=True)
    out[src] = beta
    out[own] = c[:, None, :] - np.einsum("os,sah->oah", b, beta)

    return out


def path_sse(m: gc.Moments, coef: np.ndarray) -> np.ndarray:
    """Sum of squared errors ``[A, H]`` of ``coef`` ``[F, A, H]`` on the rows of
    ``m`` (``xy`` ``[F, H]``, ``yy`` ``[H]``)."""
    f, a, h = coef.shape
    flat = coef.reshape(f, a * h)
    quad = (flat * (m.xx @ flat)).sum(axis=0).reshape(a, h)
    lin = np.einsum("fah,fh->ah", coef, m.xy)

    return m.yy[None, :] - 2 * lin + quad


def horizon_columns(m: gc.Moments, columns: np.ndarray) -> gc.Moments:
    """``m`` restricted to some target columns (horizons); X'X is shared."""
    return gc.Moments(m.xx, m.xy[:, columns], m.yy[columns], m.y_sum[columns], m.n)


def fit_ridge_cv(
    folds: Sequence[gc.Moments],
    own: np.ndarray,
    src: np.ndarray,
    alphas: Sequence[float],
    fixed: np.ndarray | None = None,
    fixed_alpha: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Per horizon, the penalty with the lowest error over ``folds`` (each held out
    in turn), and the coefficients ``[F, H]`` refitted on all folds. Without
    sources, least squares (penalties NaN). Returns ``(alpha [H], coef [F, H])``.

    ``fixed`` / ``fixed_alpha`` (``[H]``): columns with a penalty fixed per horizon
    (:func:`ridge_paths`); horizons sharing a value share one set of fits.
    """
    total = sum(folds[1:], folds[0])
    horizons = total.xy.shape[1]

    # Without fixed columns their penalty is unused, and arrives as NaN from a model
    # that had no sources (a target alone in its region); NaN matches no horizon.
    has_fixed = fixed is not None and fixed.any() and fixed_alpha is not None
    values = np.asarray(fixed_alpha) if has_fixed else np.zeros(horizons)
    chosen = np.full(horizons, np.nan)
    coef = np.zeros((total.xx.shape[0], horizons))
    for value in np.unique(values):
        cols = np.flatnonzero(values == value)
        whole = horizon_columns(total, cols)
        if not src.any():
            # No penalty to choose, but the fixed columns stay in the model: with no
            # cross source, in-region + cross is the in-region model, not own history.
            path = ridge_paths(whole, own, src, alphas[:1], fixed, value)
            coef[:, cols] = path[:, 0, :]
            continue

        sub = [horizon_columns(m, cols) for m in folds]
        cv = sum(
            path_sse(m, ridge_paths(whole - m, own, src, alphas, fixed, value))
            for m in sub
        )
        best = np.argmin(cv, axis=0)
        path = ridge_paths(whole, own, src, alphas, fixed, value)
        chosen[cols] = np.asarray(alphas)[best]
        coef[:, cols] = path[:, best, np.arange(len(cols))]

    return chosen, coef


def horizon_targets(y: np.ndarray, horizons: Sequence[int]) -> np.ndarray:
    """``[T, H]``: column h holds ``y[t + h]`` at row t (NaN past the end)."""
    return np.column_stack([sd.lagged(y, -h) for h in horizons])


def nested_day_sums(
    design: gc.Design,
    y: np.ndarray,
    in_region: np.ndarray,
    cross: np.ndarray,
    setup: NestedSetup,
    alphas: Sequence[float] = gc.RIDGE_ALPHAS,
    cross_alphas: Sequence[float] = CROSS_ALPHAS,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Held-out errors of :data:`MODELS` for one target, summed per scored day.

    Target ``y[t + h]`` (``[T]``, the target's anomaly). Fit rows: valid rows before
    the cut with a target at **every** horizon, so the fit rows, the Gram and its
    eigendecompositions are shared by all horizons (only X'y changes). Penalties are
    chosen per horizon and model by ``gc.CV_FOLDS`` contiguous blocks of the fit rows,
    from ``alphas`` (in-region, shared) or ``cross_alphas`` (the cross block alone).
    Scored rows, per horizon as in ``13``: valid, from h hours after the cut, with a
    target at t + h.

    Args:
        design: from :func:`target_design`, sources = ``in_region`` then ``cross``.
        in_region / cross: source groups (matrix columns) of each set.

    Returns:
        ``sums`` ``[H, D, F]``: D days from the cut's day (by origin), fields
        :data:`SUM_FIELDS`; ``alpha`` ``[M, H]``, the chosen penalties (for
        :data:`BOTH`, the cross block's); and the fit
        and minimum scored row counts. A horizon with fewer than ``sd.MIN_GAIN_ROWS``
        fit or scored rows is left at 0 (its gain is NaN).
    """
    t_len = len(y)
    t = np.arange(t_len)
    cut = int(t_len * setup.split)
    first_day = cut // HOURS_PER_DAY
    n_days = (t_len - 1) // HOURS_PER_DAY - first_day + 1
    targets = horizon_targets(y, setup.horizons)
    sums = np.zeros((len(setup.horizons), n_days, len(SUM_FIELDS)))
    chosen = np.full((len(MODELS), len(setup.horizons)), np.nan)

    fit = design.valid & (t < cut) & np.isfinite(targets).all(axis=1)
    counts = {"fit_rows": int(fit.sum()), "min_scored_rows": 0}
    if fit.sum() < sd.MIN_GAIN_ROWS:
        return sums, chosen, counts

    blocks = gc.fold_blocks(fit, gc.CV_FOLDS)
    folds = []
    for b in blocks:
        xb, yb = design.x[b], targets[b]
        folds.append(
            gc.Moments(
                xb.T @ xb, xb.T @ yb, (yb**2).sum(axis=0), yb.sum(axis=0), len(yb)
            )
        )
    own = design.owner < 0
    inside, outside = np.isin(design.owner, in_region), np.isin(design.owner, cross)
    fits = {
        OWN: fit_ridge_cv(folds, own, np.zeros_like(own), alphas),
        IN_REGION: fit_ridge_cv(folds, own, inside, alphas),
        BOTH_SHARED: fit_ridge_cv(folds, own, inside | outside, alphas),
        CROSS_ONLY: fit_ridge_cv(folds, own, outside, cross_alphas),
    }
    # The in-region block keeps the in-region model's penalty, horizon by horizon;
    # only the cross block's penalty is chosen here.
    fits[BOTH] = fit_ridge_cv(
        folds, own, outside, cross_alphas, fixed=inside, fixed_alpha=fits[IN_REGION][0]
    )
    for m, model in enumerate(MODELS):
        chosen[m] = fits[model][0]
    coef = np.stack([fits[model][1] for model in MODELS], axis=-1)  # [F, H, M]

    scored_counts = []
    for k, h in enumerate(setup.horizons):
        score = design.valid & (t >= cut + h) & np.isfinite(targets[:, k])
        scored_counts.append(int(score.sum()))
        if score.sum() < sd.MIN_GAIN_ROWS:
            continue
        yk = targets[score, k]
        errors = (yk[:, None] - design.x[score] @ coef[:, k, :]) ** 2
        day = t[score] // HOURS_PER_DAY - first_day
        fields = [np.ones_like(yk), yk, yk**2, *errors.T]
        for f, w in enumerate(fields):
            sums[k, :, f] = np.bincount(day, w, n_days)
    counts["min_scored_rows"] = min(scored_counts)

    return sums, chosen, counts


def nested_sweep(
    x: np.ndarray, region: np.ndarray, targets: Sequence[int], setup: NestedSetup
) -> tuple[np.ndarray, pl.DataFrame]:
    """:func:`nested_day_sums` for each target, one design at a time.

    ``region`` ``[N]``: each column's region. For target j, in-region sources are the
    other groups of j's region, cross sources every group of the other regions.
    Returns ``sums`` ``[J, H, D, F]`` (``targets`` order) and a table with one row per
    target, model and horizon: ``target``, ``model``, ``horizon``, ``alpha``,
    ``fit_rows``, ``min_scored_rows``.
    """
    columns = np.arange(x.shape[1])
    all_sums, rows = [], []
    for n, j in enumerate(targets, start=1):
        in_region = columns[(region == region[j]) & (columns != j)]
        cross = columns[region != region[j]]
        design = target_design(x, j, np.concatenate([in_region, cross]), setup)
        sums, alpha, counts = nested_day_sums(design, x[:, j], in_region, cross, setup)
        del design
        all_sums.append(sums)
        rows += [
            {"target": int(j), "model": model, "horizon": h, "alpha": float(a)} | counts
            for model, per_h in zip(MODELS, alpha, strict=True)
            for h, a in zip(setup.horizons, per_h, strict=True)
        ]
        if n % 20 == 0:
            logger.info("nested sweep: %d / %d targets", n, len(targets))
    logger.info("nested sweep: %d targets", len(targets))

    return np.stack(all_sums), pl.DataFrame(rows)


def model_r2(sums: np.ndarray) -> np.ndarray:
    """Held-out R² ``[..., M]`` of each model from ``sums`` ``[..., D, F]`` (summed
    over days; SST around the scored rows' own mean). NaN where nothing was scored."""
    total = sums.sum(axis=-2)
    n, sy, syy = total[..., 0], total[..., 1], total[..., 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        sst = syy - sy**2 / n
        r2 = 1 - total[..., 3:] / sst[..., None]

    return np.where(((n > 0) & (sst > 0))[..., None], r2, np.nan)


def gains(r2: np.ndarray) -> dict[str, np.ndarray]:
    """Held-out R² gain of each of :data:`COMPARISONS` from ``r2`` ``[..., M]``."""
    index = {m: k for k, m in enumerate(MODELS)}
    return {
        name: r2[..., index[better]] - r2[..., index[reference]]
        for name, better, reference in COMPARISONS
    }


def bootstrap_r2(sums: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """``[B, ..., M]`` R² of each resample: days reweighted by ``weights`` ``[B, D]``
    (``hourly_direction.block_weights``), ``sums`` ``[..., D, F]``."""
    days = sums.shape[-2]
    flat = np.moveaxis(sums, -2, 0).reshape(days, -1)
    resampled = (weights @ flat).reshape(weights.shape[0], *np.delete(sums.shape, -2))
    return model_r2(resampled[..., None, :])


def gain_summary(
    sums: np.ndarray,
    weights: np.ndarray,
    horizons: Sequence[int],
    level: float = 0.9,
) -> pl.DataFrame:
    """Median over targets of each gain per horizon, with a weekly-block interval.

    ``sums`` ``[J, H, D, F]``; every resample reweights the same days for every
    target, so a regional episode stays whole. Columns: ``comparison``, ``horizon``,
    ``targets`` (with a score), ``r2_reference`` (median), ``gain`` (median over
    targets), ``lo`` / ``hi`` (``level`` interval of that median), ``positive_share``
    (targets with gain > 0).
    """
    point = model_r2(sums)  # [J, H, M]
    boot = bootstrap_r2(sums, weights)  # [B, J, H, M]
    index = {m: k for k, m in enumerate(MODELS)}
    point_gain, boot_gain = gains(point), gains(boot)
    tail = (1 - level) / 2
    rows = []
    for name, _, reference in COMPARISONS:
        g, gb = point_gain[name], np.nanmedian(boot_gain[name], axis=1)
        lo, hi = np.nanquantile(gb, [tail, 1 - tail], axis=0)
        for k, h in enumerate(horizons):
            scored = np.isfinite(g[:, k])
            rows.append(
                {
                    "comparison": name,
                    "horizon": h,
                    "targets": int(scored.sum()),
                    "r2_reference": float(np.nanmedian(point[:, k, index[reference]])),
                    "gain": float(np.nanmedian(g[:, k])),
                    "lo": float(lo[k]),
                    "hi": float(hi[k]),
                    "positive_share": float((g[scored, k] > 0).mean()),
                }
            )

    return pl.DataFrame(rows)


def per_target_gains(
    sums: np.ndarray, targets: Sequence[int], horizons: Sequence[int]
) -> pl.DataFrame:
    """One row per target, horizon and comparison: ``target``, ``horizon``,
    ``comparison``, ``gain``."""
    g = gains(model_r2(sums))
    return pl.DataFrame(
        [
            {"target": int(j), "horizon": h, "comparison": name, "gain": float(v[a, k])}
            for name, v in g.items()
            for a, j in enumerate(targets)
            for k, h in enumerate(horizons)
        ]
    )
