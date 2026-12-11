"""Many source groups at once: a ceiling for linear graphs (``13_graph_ceiling``).

``09`` added one source group at a time to a target's own history. Here a target
group's anomaly at t + h is regressed on its own lags plus the lags of many sources
at once, with ridge (penalty chosen by blocked cross-validation on the fit part) and
lasso (to see which sources it keeps). The held-out gain over the own-history model
bounds what a *linear* graph over those sources can add.

Every fit is computed from least-squares moments (X'X, X'y, y'y) of row blocks, so
each source subset, penalty and cross-validation fold of one target and horizon
reuses a single pass over the rows. Own lags (and the intercept) are never
penalised: the own model is plain least squares, as in ``09``, and only the sources
are shrunk.

Train only (D-031). Matrices are ``[T, N]`` (hours × groups) with NaN where a value
is missing; row t of a design matrix holds what is known at origin t.
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import polars as pl
import scipy.linalg
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import lasso_path

from scripts.eda.spatial_decay import (
    MIN_GAIN_ROWS,
    GainSetup,
    direction_class,
    hour_matrix,
    lagged,
)
from scripts.silver.build import LayerReader
from scripts.silver.nodes import GROUP
from scripts.silver.time import TIME
from scripts.utils.paths import DataPaths

logger = logging.getLogger(__name__)

# Column owners in a design matrix: the intercept, the target's own inputs, and
# otherwise the source group's matrix column (≥ 0).
INTERCEPT, OWN = -2, -1
# Added (times the row count) to the diagonal of the lasso's residual Gram, so a
# source column that is all zero on the fit rows (a source not yet commissioned)
# does not make its Cholesky factor singular.
JITTER = 1e-9
# Eigenvalues of the own columns' Gram below this fraction of the largest count as
# zero (exact collinearity up to rounding).
RANK_TOL = 1e-10
# A column whose standard deviation is below this is constant (an indicator that
# never fires): it is left unscaled.
MIN_SCALE = 1e-12
# Ridge penalties per fit row, on standardised source columns. The grid spans "the
# sources barely shrunk" to "the sources shrunk to nothing"; picks at either end are
# counted in the notebook.
RIDGE_ALPHAS = tuple(float(a) for a in np.logspace(-4, 2, 13))
# Lasso: penalties from the smallest that zeroes every source down to this fraction
# of it, on a log grid. Below about 1% of it, coordinate descent on ~670 strongly
# correlated columns converges slowly and keeps nearly every source anyway.
LASSO_ALPHA_RATIO, LASSO_ALPHAS = 1e-2, 12
LASSO_MAX_ITER, LASSO_TOL = 2_000, 1e-4
# Contiguous blocks of the fit part (about 8 months each). Each fold costs one
# eigendecomposition per source set, so few folds keep 134 targets affordable.
CV_FOLDS = 3

# Direction families of source sets (``09``'s classes, the target's SIGEL wind).
NEAREST, UPWIND, UPWIND_HALF, DOWNWIND, ALL = (
    "nearest",
    "upwind",
    "upwind half-plane",
    "downwind",
    "all",
)


# --- inputs ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Channel:
    """One input variable of the design.

    ``values``: ``[T, N]``. ``lags``: hours back read at each origin (0 = the
    origin). ``fill``: NaN becomes 0 (for an anomaly, its mean, so a missing value
    carries no information; for a share, "none") instead of dropping the row;
    otherwise a NaN drops the row.
    ``indicator``: adds a 0/1 column, 1 where the value at the origin is NaN, so the
    model can tell a filled 0 from a real one.
    """

    name: str
    values: np.ndarray
    lags: tuple[int, ...]
    fill: bool
    indicator: bool = False


def channel_columns(channel: Channel, node: int) -> tuple[np.ndarray, list[str]]:
    """``[T, C]`` columns of one channel for one node, and their names."""
    series = channel.values[:, node]
    columns = [lagged(series, k) for k in channel.lags]
    names = [f"{channel.name}_lag{k}" for k in channel.lags]
    if channel.indicator:
        columns.append(np.isnan(series).astype(np.float64))
        names.append(f"{channel.name}_missing")
    block = np.column_stack(columns)
    if channel.fill:
        block = np.nan_to_num(block, nan=0.0)

    return block, names


@dataclass
class Design:
    """A design matrix for one target group.

    ``x``: ``[T, F]`` float64, column 0 the intercept. ``owner``: ``[F]``,
    :data:`INTERCEPT`, :data:`OWN` or the source group's column. ``names``: ``[F]``.
    ``valid``: ``[T]``, rows with every column finite.
    """

    x: np.ndarray
    owner: np.ndarray
    names: list[str]
    valid: np.ndarray


def design_matrix(
    own: Sequence[Channel],
    sources: Sequence[Channel],
    target: int,
    source_nodes: Sequence[int],
) -> Design:
    """Intercept, the target's ``own`` channels, then each source's ``sources``
    channels, in ``source_nodes`` order. Only values at the origin and before enter
    (lags ≥ 0), so no row sees the future."""
    n = own[0].values.shape[0]
    blocks, owner, names = [np.ones((n, 1))], [INTERCEPT], ["intercept"]
    for channel in own:
        block, cols = channel_columns(channel, target)
        blocks.append(block)
        owner += [OWN] * len(cols)
        names += [f"own_{c}" for c in cols]
    for node in source_nodes:
        for channel in sources:
            block, cols = channel_columns(channel, node)
            blocks.append(block)
            owner += [int(node)] * len(cols)
            names += [f"src{node}_{c}" for c in cols]
    x = np.hstack(blocks)

    return Design(x, np.asarray(owner), names, np.isfinite(x).all(axis=1))


def standardise(design: Design, rows: np.ndarray) -> None:
    """Divide every non-intercept column by its standard deviation over ``rows``,
    in place, so one ridge or lasso penalty treats all sources alike. Columns are not
    centred: the unpenalised intercept absorbs the means exactly."""
    if not rows.any():
        return
    scale = np.nanstd(design.x[rows], axis=0)
    scale[(scale < MIN_SCALE) | (design.owner == INTERCEPT)] = 1.0
    design.x /= scale


# --- least squares on moments ---------------------------------------------------------


@dataclass
class Moments:
    """Sufficient statistics of least squares on a set of rows: ``xx`` ``[F, F]``,
    ``xy`` ``[F]``, ``yy`` and ``y_sum`` (scalars), ``n`` rows."""

    xx: np.ndarray
    xy: np.ndarray
    yy: float
    y_sum: float
    n: int

    def __add__(self, other: Moments) -> Moments:
        return Moments(
            self.xx + other.xx,
            self.xy + other.xy,
            self.yy + other.yy,
            self.y_sum + other.y_sum,
            self.n + other.n,
        )

    def __sub__(self, other: Moments) -> Moments:
        return Moments(
            self.xx - other.xx,
            self.xy - other.xy,
            self.yy - other.yy,
            self.y_sum - other.y_sum,
            self.n - other.n,
        )

    @property
    def sst(self) -> float:
        """Sum of squares of y around its mean on these rows."""
        return self.yy - self.y_sum**2 / self.n if self.n else np.nan


def gram(x: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """``X'X`` ``[F, F]`` of ``x`` ``[T, F]`` over boolean ``rows``."""
    xr = x[rows]
    return xr.T @ xr


def moments(
    x: np.ndarray, y: np.ndarray, rows: np.ndarray, xx: np.ndarray | None = None
) -> Moments:
    """:class:`Moments` of ``x`` ``[T, F]`` and ``y`` ``[T]`` over boolean ``rows``.

    ``xx``: ``X'X`` over these rows if already known (the costly part; X'y is a
    matrix-vector product).
    """
    xr, yr = x[rows], y[rows]
    if xx is None:
        xx = xr.T @ xr
    return Moments(xx, xr.T @ yr, float(yr @ yr), float(yr.sum()), len(yr))


def sse(m: Moments, coef: np.ndarray) -> float:
    """Sum of squared errors of ``coef`` (``[F]``) over the rows of ``m``."""
    # A full matrix-vector product: cheaper than copying the non-zero block out.
    return float(m.yy - 2 * coef @ m.xy + coef @ (m.xx @ coef))


def partial_out(
    m: Moments, own: np.ndarray, src: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Moments of the source columns and y after regressing both on the own columns
    (Frisch–Waugh): the residual Gram ``[S, S]``, residual X'y ``[S]``, and the maps
    ``B`` ``[O, S]`` and ``c`` ``[O]`` from own columns to sources and to y.

    A penalty on the sources alone, fitted on these, equals the full model with the
    own columns unpenalised.
    """
    # Pseudo-inverse, not a solve: own columns can be exactly collinear (with the
    # real inputs, intercept = share present + missing indicator wherever a share is
    # 1 or missing), and least squares is then still defined, by its minimum-norm
    # solution.
    lam, vec = np.linalg.eigh(m.xx[np.ix_(own, own)])
    keep = lam > RANK_TOL * max(lam.max(), 0)
    inverse = (vec[:, keep] / lam[keep]) @ vec[:, keep].T
    os_ = m.xx[np.ix_(own, src)]
    b = inverse @ os_
    c = inverse @ m.xy[own]
    gram_src = m.xx[np.ix_(src, src)] - os_.T @ b
    xy = m.xy[src] - os_.T @ c

    return gram_src, xy, b, c


def ridge_path(
    m: Moments, own: np.ndarray, src: np.ndarray, alphas: Sequence[float]
) -> np.ndarray:
    """Ridge coefficients for each penalty, ``[F, A]`` (zero outside ``own | src``).

    Minimises ``‖y − Xb‖² + alpha · n · ‖b_src‖²``: own columns unpenalised. After
    partialling out the own columns, one eigendecomposition of the sources' residual
    Gram gives every penalty. Without sources, plain least squares on ``own``.
    """
    out = np.zeros((len(m.xy), len(alphas)))
    gram_src, xy, b, c = partial_out(m, own, src)
    if not src.any():
        out[own] = c[:, None]
        return out

    lam, vec = np.linalg.eigh(gram_src)
    shrink = 1 / (np.maximum(lam, 0)[:, None] + np.asarray(alphas)[None, :] * m.n)
    beta = vec @ ((vec.T @ xy)[:, None] * shrink)
    out[src] = beta
    out[own] = c[:, None] - b @ beta

    return out


def fold_blocks(rows: np.ndarray, k: int) -> list[np.ndarray]:
    """``k`` contiguous blocks of the True entries of ``rows`` (``[T]`` bool), in
    time order, as ``[T]`` masks.

    Contiguous, not shuffled: hours a few apart are nearly the same, so a shuffled
    fold would be scored on near-copies of its training rows. Rows at a block's edge
    still see their neighbours across it, a small optimism shared by every penalty.
    """
    index = np.flatnonzero(rows)
    out = []
    for part in np.array_split(index, k):
        mask = np.zeros(len(rows), dtype=bool)
        mask[part] = True
        out.append(mask)

    return out


def fit_ridge(
    folds: Sequence[Moments],
    own: np.ndarray,
    src: np.ndarray,
    alphas: Sequence[float],
) -> tuple[float, np.ndarray]:
    """The penalty with the lowest cross-validated error over ``folds`` (each held
    out in turn), and the coefficients ``[F]`` refitted on all of them. Without
    sources, plain least squares (alpha NaN)."""
    total = sum(folds[1:], folds[0])
    if not src.any():
        return np.nan, ridge_path(total, own, src, alphas[:1])[:, 0]

    cv = np.zeros(len(alphas))
    for m in folds:
        path = ridge_path(total - m, own, src, alphas)
        cv += [sse(m, path[:, a]) for a in range(len(alphas))]
    best = int(np.argmin(cv))

    return float(alphas[best]), ridge_path(total, own, src, alphas[best : best + 1])[
        :, 0
    ]


def lasso_from_moments(
    m: Moments, own: np.ndarray, src: np.ndarray, alphas: np.ndarray
) -> np.ndarray:
    """Lasso coefficients of the full model for each penalty, ``[F, A]`` (zero
    outside ``own | src``), own columns unpenalised.

    Minimises ``‖y − Xb‖² / (2n) + alpha · ‖b_src‖₁``. The data enter only through
    their moments: with the residual Gram ``G = LLᵀ``, least squares on the
    ``[S, S]`` pseudo-data ``X̃ = Lᵀ``, ``ỹ = L⁻¹ X'y`` has the same objective up to a
    constant, and scikit-learn's solver scales by its own row count S, so the
    penalty is passed as ``alpha · n / S``.
    """
    gram, xy, b, c = partial_out(m, own, src)
    s = src.sum()
    chol = np.linalg.cholesky(gram + JITTER * m.n * np.eye(s))
    x_tilde = chol.T
    y_tilde = scipy.linalg.solve_triangular(chol, xy, lower=True)
    # The smallest penalties may stop at the iteration limit: their coefficients are
    # close to the optimum, and cross-validation rarely picks them. Logged, not shown.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        _, path, _ = lasso_path(
            x_tilde,
            y_tilde,
            alphas=alphas * m.n / s,
            max_iter=LASSO_MAX_ITER,
            tol=LASSO_TOL,
        )
    if caught:
        logger.debug("lasso: %d penalties not converged", len(caught))

    out = np.zeros((len(m.xy), len(alphas)))
    out[src] = path
    out[own] = c[:, None] - b @ path

    return out


def lasso_alphas(m: Moments, own: np.ndarray, src: np.ndarray) -> np.ndarray:
    """``[A]`` log grid, descending, from the smallest penalty that zeroes every
    source (``max |X'y| / n`` after partialling out the own columns)."""
    _, xy, _, _ = partial_out(m, own, src)
    top = np.abs(xy).max() / m.n
    return top * np.logspace(0, np.log10(LASSO_ALPHA_RATIO), LASSO_ALPHAS)


def fit_lasso(
    folds: Sequence[Moments], own: np.ndarray, src: np.ndarray
) -> tuple[float, np.ndarray]:
    """Cross-validated lasso penalty over ``folds`` and the coefficients refitted
    on all of them (``[F]``)."""
    total = sum(folds[1:], folds[0])
    alphas = lasso_alphas(total, own, src)
    cv = np.zeros(len(alphas))
    for m in folds:
        path = lasso_from_moments(total - m, own, src, alphas)
        cv += [sse(m, path[:, a]) for a in range(len(alphas))]
    best = int(np.argmin(cv))
    coef = lasso_from_moments(total, own, src, alphas[best : best + 1])[:, 0]

    return float(alphas[best]), coef


# --- source sets ----------------------------------------------------------------------


@dataclass(frozen=True)
class SourceSet:
    """Source groups (matrix columns) added to a target. ``k`` None means all."""

    family: str
    k: int | None
    nodes: np.ndarray


def source_sets(pairs: pl.DataFrame, target: int, ks: Sequence[int]) -> list[SourceSet]:
    """For each family and k, the k nearest candidate sources of ``target``, plus
    every other group (``all``).

    ``pairs``: ``spatial_decay.pair_geometry`` (``i`` the source, ``j`` the target).
    Families: :data:`NEAREST` (any direction); :data:`UPWIND` and :data:`DOWNWIND`
    (``09``'s along-wind classes, within 30° of the target's prevailing axis);
    :data:`UPWIND_HALF` (source anywhere upwind, within 90°). A family with fewer
    than k candidates uses all it has (``nodes`` may be shorter than k, or empty:
    the set then equals the own model).
    """
    candidates = (
        pairs.filter(pl.col("j") == target)
        .with_columns(direction_class().alias("_direction"))
        .sort("distance_km", "i")
    )
    members = {
        NEAREST: candidates,
        UPWIND: candidates.filter(pl.col("_direction") == "along_upwind"),
        UPWIND_HALF: candidates.filter(pl.col("upwind")),
        DOWNWIND: candidates.filter(pl.col("_direction") == "along_downwind"),
    }
    out = [
        SourceSet(family, k, frame["i"].head(k).to_numpy())
        for family, frame in members.items()
        for k in ks
    ]
    out.append(SourceSet(ALL, None, candidates["i"].to_numpy()))

    return out


def wind_angle() -> pl.Expr:
    """Angle (0–180°) between the line source → target and where the target's
    prevailing wind blows to: 0 means the source is straight upwind, 180 straight
    downwind. From ``pair_geometry``'s ``axis_angle_deg`` and ``upwind``."""
    return (
        pl.when(pl.col("upwind"))
        .then(pl.col("axis_angle_deg"))
        .otherwise(180 - pl.col("axis_angle_deg"))
    )


# --- per-target sweep -----------------------------------------------------------------

Subsets = Callable[[int], dict[str, np.ndarray]]


@dataclass(frozen=True)
class SweepResult:
    """``scores``: one row per horizon, source set and scored subset (sums of
    squares of the own and the full model). ``weights``: lasso weight of each source
    (sum of |standardised coefficient| over its lags), one row per horizon and
    source."""

    scores: list[dict]
    weights: list[dict]


def target_sweep(
    design: Design,
    y: np.ndarray,
    sets: Sequence[SourceSet],
    horizons: Sequence[int],
    setup: GainSetup,
    subsets: Subsets | None = None,
    lasso_horizons: Sequence[int] = (),
    rows: np.ndarray | None = None,
) -> SweepResult:
    """Held-out errors of the own model and of own + each source set, per horizon.

    Target: ``y[t + h]`` (``[T]``, the target group's anomaly). Fit rows: valid
    rows before the split (``setup.split`` of the hours); scored rows start h hours
    after it, as in ``09``. Ridge penalties are chosen by :data:`CV_FOLDS` blocked
    folds of the fit rows; for horizons in ``lasso_horizons``, the :data:`ALL` set
    is also fitted with lasso (family ``all (lasso)``).

    ``subsets``: for a horizon, extra ``[T]`` masks (aligned with the origin t)
    scored separately, e.g. ramp hours; ``all`` (every scored row) is always there.
    ``rows``: optional ``[T]`` restriction of the usable rows (to score two designs
    on the same rows).
    """
    t = np.arange(len(y))
    cut = int(len(y) * setup.split)
    usable = design.valid if rows is None else design.valid & rows
    own = design.owner < 0
    scores, weights = [], []

    # X'X is the costly part and does not depend on h: computed once over the rows
    # usable at any horizon, then the few rows a horizon loses (no target at t + h,
    # the later start of scoring) are subtracted.
    # Only rows with a target at some horizon: with filled inputs, a target's
    # pre-commissioning hours are valid rows, and a fold made of them would be empty.
    targets = np.column_stack([lagged(y, -h) for h in horizons])
    usable = usable & np.isfinite(targets).any(axis=1)
    base_fit = usable & (t < cut)
    base_score = usable & (t >= cut + min(horizons))
    blocks = fold_blocks(base_fit, CV_FOLDS)
    block_xx = [gram(design.x, b) for b in blocks]
    score_xx = gram(design.x, base_score)

    for h in horizons:
        target = lagged(y, -h)
        has = np.isfinite(target)
        fit = base_fit & has
        score = base_score & has & (t >= cut + h)
        if fit.sum() < MIN_GAIN_ROWS or score.sum() < MIN_GAIN_ROWS:
            logger.debug(
                "horizon %d: too few rows (%d fit, %d scored)",
                h,
                *map(int, (fit.sum(), score.sum())),
            )
            continue

        folds = [
            moments(design.x, target, b & has, xx - gram(design.x, b & ~has))
            for b, xx in zip(blocks, block_xx, strict=True)
        ]
        scored = {
            "all": moments(
                design.x, target, score, score_xx - gram(design.x, base_score & ~score)
            )
        }
        for name, mask in (subsets(h) if subsets else {}).items():
            scored[name] = moments(design.x, target, score & mask)
        _, own_coef = fit_ridge(folds, own, np.zeros_like(own), RIDGE_ALPHAS)
        own_sse = {name: sse(m, own_coef) for name, m in scored.items()}

        fits = []
        for s in sets:
            src = np.isin(design.owner, s.nodes)
            alpha, coef = fit_ridge(folds, own, src, RIDGE_ALPHAS)
            fits.append((s.family, s.k, len(s.nodes), alpha, coef))
        if h in lasso_horizons:
            every = next(s for s in sets if s.family == ALL).nodes
            alpha, coef = fit_lasso(folds, own, np.isin(design.owner, every))
            fits.append((f"{ALL} (lasso)", None, len(every), alpha, coef))
            weights += source_weights(design.owner, coef, h)

        for family, k, n_sources, alpha, coef in fits:
            for name, m in scored.items():
                scores.append(
                    {
                        "horizon": h,
                        "family": family,
                        "k": k,
                        "n_sources": n_sources,
                        "alpha": alpha,
                        "subset": name,
                        "n_fit": int(fit.sum()),
                        "n": m.n,
                        "sst": m.sst,
                        "sse_own": own_sse[name],
                        "sse_full": sse(m, coef),
                    }
                )

    return SweepResult(scores, weights)


def source_weights(owner: np.ndarray, coef: np.ndarray, horizon: int) -> list[dict]:
    """Per source: ``weight`` = sum of |coefficient| over its columns (columns are
    standardised, so weights compare across sources) and ``kept`` (weight > 0)."""
    sources = np.unique(owner[owner >= 0])
    weight = [float(np.abs(coef[owner == s]).sum()) for s in sources]
    return [
        {"horizon": horizon, "source": int(s), "weight": w, "kept": w > 0}
        for s, w in zip(sources, weight, strict=True)
    ]


def sweep_all_targets(
    targets: Sequence[int],
    build: Callable[[int], tuple[Design, list[SourceSet]]],
    y: np.ndarray,
    horizons: Sequence[int],
    setup: GainSetup,
    subsets: Callable[[int], Subsets | None] | None = None,
    lasso_horizons: Sequence[int] = (),
    rows: Callable[[int], np.ndarray] | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """:func:`target_sweep` for each target, one design at a time (a design for
    all sources is ≈ 28k × 700 floats, so only one is held).

    ``build``: target → its design (standardised) and source sets. ``y``: ``[T, N]``
    anomalies predicted. ``subsets`` / ``rows``: per target, as in
    :func:`target_sweep`. Returns the score and lasso-weight tables, with a
    ``target`` column.
    """
    scores, weights = [], []
    for n, j in enumerate(targets, start=1):
        design, sets = build(j)
        result = target_sweep(
            design,
            y[:, j],
            sets,
            horizons,
            setup,
            subsets(j) if subsets else None,
            lasso_horizons,
            rows(j) if rows else None,
        )
        scores += [r | {"target": j} for r in result.scores]
        weights += [r | {"target": j} for r in result.weights]
        del design
        if n % 20 == 0:
            logger.info("sweep: %d / %d targets", n, len(targets))
    logger.info("sweep: %d targets, %d score rows", len(targets), len(scores))

    return pl.DataFrame(scores), pl.DataFrame(weights)


# --- summaries ------------------------------------------------------------------------


def with_skill(scores: pl.DataFrame) -> pl.DataFrame:
    """Add ``r2_own``, ``r2_full``, ``gain`` (R² points) and ``mse_reduction``
    (share of the own model's squared error removed by the sources)."""
    return scores.with_columns(
        (1 - pl.col("sse_own") / pl.col("sst")).alias("r2_own"),
        (1 - pl.col("sse_full") / pl.col("sst")).alias("r2_full"),
        ((pl.col("sse_own") - pl.col("sse_full")) / pl.col("sst")).alias("gain"),
        (1 - pl.col("sse_full") / pl.col("sse_own")).alias("mse_reduction"),
    )


def quartiles(frame: pl.DataFrame, by: Sequence[str], column: str) -> pl.DataFrame:
    """Targets, 25th percentile, median and 75th percentile of ``column`` per ``by``."""
    return (
        frame.group_by(*by)
        .agg(
            pl.len().alias("targets"),
            pl.col(column).quantile(0.25).alias("q25"),
            pl.col(column).median().alias("median"),
            pl.col(column).quantile(0.75).alias("q75"),
        )
        .sort(*by, nulls_last=True)
    )


# --- ramps ----------------------------------------------------------------------------


def ramp_size(x: np.ndarray, horizon: int) -> np.ndarray:
    """``|x[t + horizon] − x[t]|`` (same shape as ``x``, NaN where either is)."""
    out = np.full(x.shape, np.nan)
    out[: len(x) - horizon] = np.abs(x[horizon:] - x[: len(x) - horizon])
    return out


def ramp_thresholds(
    cf: np.ndarray, horizons: Sequence[int], quantiles: Sequence[float]
) -> pl.DataFrame:
    """Ramp threshold (capacity factor) per horizon and quantile, pooled over every
    group and hour of ``cf`` (``[T, N]``): ``horizon``, ``quantile``,
    ``threshold``."""
    rows = []
    for h in horizons:
        size = ramp_size(cf, h)
        values = np.nanquantile(size, quantiles)
        rows += [
            {"horizon": h, "quantile": q, "threshold": float(v)}
            for q, v in zip(quantiles, values, strict=True)
        ]

    return pl.DataFrame(rows)


def ramp_masks(cf: np.ndarray, thresholds: pl.DataFrame) -> Callable[[int], Subsets]:
    """Per target j, a :data:`Subsets` giving, for a horizon, ``ramp_q<q>``: the
    change of ``cf`` (``[T, N]``) from t to t + h reaches the threshold of quantile
    q. Only horizons present in ``thresholds`` get masks.

    Every scored row has both cf(t) (the own lag 0) and cf(t + h) (the target), so
    its calm complement is the scored rows minus the ramp rows (:func:`ramp_errors`
    derives it from sums instead of scoring it again). The masks look at t + h:
    they stratify the evaluation, they are never inputs.
    """

    def for_target(j: int) -> Subsets:
        def masks(h: int) -> dict[str, np.ndarray]:
            size = ramp_size(cf[:, j], h)
            rows = thresholds.filter(pl.col("horizon") == h)
            return {
                f"{RAMP}{q:g}": size >= thr
                for q, thr in rows.select("quantile", "threshold").iter_rows()
            }

        return masks

    return for_target


RAMP = "ramp_q"


def ramp_errors(scores: pl.DataFrame) -> pl.DataFrame:
    """Mean squared errors on ramp and calm hours per target, horizon, source set
    and quantile, from :func:`target_sweep`'s sums (calm = all scored − ramp).

    Columns: ``quantile``, ``stratum`` (``ramp`` / ``calm``), ``n``, ``mse_own``,
    ``mse_full``, ``mse_reduction`` (share of the own model's error removed).
    """
    keys = ["target", "horizon", "family", "k"]
    whole = scores.filter(pl.col("subset") == "all").select(
        *keys, pl.col("n").alias("n_all"), "sse_own", "sse_full"
    )
    ramp = (
        scores.filter(pl.col("subset").str.starts_with(RAMP))
        .with_columns(
            pl.col("subset").str.strip_prefix(RAMP).cast(pl.Float64).alias("quantile")
        )
        .join(whole, on=keys, suffix="_all", nulls_equal=True)
    )
    calm = ramp.select(
        *keys,
        "quantile",
        pl.lit("calm").alias("stratum"),
        (pl.col("n_all") - pl.col("n")).alias("n"),
        (pl.col("sse_own_all") - pl.col("sse_own")).alias("sse_own"),
        (pl.col("sse_full_all") - pl.col("sse_full")).alias("sse_full"),
    )
    both = pl.concat(
        [
            ramp.select(
                *keys,
                "quantile",
                pl.lit("ramp").alias("stratum"),
                "n",
                "sse_own",
                "sse_full",
            ),
            calm,
        ]
    )

    return both.with_columns(
        (pl.col("sse_own") / pl.col("n")).alias("mse_own"),
        (pl.col("sse_full") / pl.col("n")).alias("mse_full"),
        (1 - pl.col("sse_full") / pl.col("sse_own")).alias("mse_reduction"),
    ).drop("sse_own", "sse_full")


def complete_lags(series: np.ndarray, lags: Sequence[int]) -> np.ndarray:
    """``[T]`` True where ``series`` (``[T]``) has a value at every lag."""
    return np.all([np.isfinite(lagged(series, k)) for k in lags], axis=0)


def present_at_horizon(values: np.ndarray) -> Callable[[int], Subsets]:
    """Per target j, a :data:`Subsets` with ``main``: rows whose ``values[t + h,
    j]`` exists (``[T, N]``; for the main score, ``target_capacity_factor``)."""

    def for_target(j: int) -> Subsets:
        return lambda h: {"main": np.isfinite(lagged(values[:, j], -h))}

    return for_target


# --- loading --------------------------------------------------------------------------

INPUT_COLUMNS = (
    "input_capacity_factor",
    "limited_share",
    "share_present",
    "target_capacity_factor",
)


def input_matrices(
    paths: DataPaths, groups: Sequence[str], times: pl.Series, end: datetime
) -> dict[str, np.ndarray]:
    """``[T, N]`` matrices of the model's real inputs and of the main score, over
    the train hours ``times`` (``spatial_decay.train_matrices``), ``groups`` order.

    Keys: ``input_capacity_factor`` (measured output, curtailed, causal D-032
    mask), ``limited_share`` and ``share_present`` (0–1), ``target_capacity_factor``
    (the main score: null on curtailed and masked hours). NaN where null.
    """
    frame = (
        LayerReader(paths)
        .silver("node_hour", [GROUP, TIME, *INPUT_COLUMNS])
        .filter((pl.col(TIME) <= end) & pl.col(GROUP).is_in(list(groups)))
        .collect(engine="streaming")
    )
    out = {c: hour_matrix(frame, c, groups, times) for c in INPUT_COLUMNS}
    for c, m in out.items():
        logger.info("%s: %.1f%% of group-hours null", c, 100 * np.isnan(m).mean())

    return out
