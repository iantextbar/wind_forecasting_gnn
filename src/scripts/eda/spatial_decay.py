"""How shared variation between nodes fades with distance (``09_silver_spatial_decay``).

Evidence for the shape of D-035's learned edge kernel ``w(d)``: anomalies (each
group's month-and-hour climatology removed) are correlated between every pair of
groups at lags −K…K, the pairs are described by distance and angle to the wind, and
candidate decay kernels are compared on nodes held out of the fit.

Train only (D-031): the answers shape the model. Matrices are ``[T, N]`` (hours ×
groups) with NaN where a value is masked or the group is inactive.
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import polars as pl
from scipy.optimize import curve_fit
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

from scripts.eda.silver import era5_speed
from scripts.eda.structure import lagged_correlations, peak_lag
from scripts.silver.build import LayerReader
from scripts.silver.nodes import GROUP
from scripts.silver.time import HOUR, ONS_TIME_ZONE, TIME
from scripts.utils.geo import angle_difference_deg, bearing_deg, haversine_km
from scripts.utils.paths import DataPaths

logger = logging.getLogger(__name__)


# --- matrices -------------------------------------------------------------------


def hour_matrix(
    frame: pl.DataFrame, column: str, groups: Sequence[str], times: pl.Series
) -> np.ndarray:
    """``[T, N]`` float64 of ``column`` per hour (``times`` order) and group
    (``groups`` order); NaN where the frame has no value."""
    wide = (
        frame.select(TIME, pl.col(GROUP).cast(pl.String), column)
        .pivot(on=GROUP, index=TIME, values=column)
        .join(pl.DataFrame({TIME: times}), on=TIME, how="right")
    )
    missing = [g for g in groups if g not in wide.columns]
    wide = wide.with_columns(pl.lit(None, dtype=pl.Float64).alias(g) for g in missing)

    return wide.select(groups).to_numpy().astype(np.float64)


def local_calendar(times: pl.Series) -> tuple[np.ndarray, np.ndarray]:
    """Local month and hour of day (Brasília, interval start) of end-labelled times."""
    start = (times - HOUR).dt.convert_time_zone(ONS_TIME_ZONE)
    return start.dt.month().to_numpy(), start.dt.hour().to_numpy()


def climatology_anomalies(
    x: np.ndarray, month: np.ndarray, hour: np.ndarray
) -> np.ndarray:
    """``x`` minus each column's mean for the same month and hour of day.

    Removes the seasonal and daily cycles, which every group shares and which would
    make distant groups look correlated at any distance. ``month`` and ``hour`` are
    ``[T]``; the result is ``[T, N]`` with NaN where ``x`` is NaN.
    """
    out = np.full_like(x, np.nan)
    for m in np.unique(month):
        for h in np.unique(hour):
            rows = (month == m) & (hour == h)
            if rows.any():
                # A group inactive in this cell has no mean: its anomalies stay NaN.
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    mean = np.nanmean(x[rows], axis=0)
                out[rows] = x[rows] - mean

    return out


def rank_transform(x: np.ndarray) -> np.ndarray:
    """Each column replaced by its ranks scaled to (0, 1), NaN kept.

    Pearson correlation of ranks is Spearman's: it sees any monotonic relationship,
    not only a linear one. Ranks are taken over each column's own values, not over
    each pair's common hours (close when most hours overlap).
    """
    out = np.full_like(x, np.nan)
    for j in range(x.shape[1]):
        valid = ~np.isnan(x[:, j])
        values = x[valid, j]
        order = values.argsort(kind="stable")
        ranks = np.empty(len(values))
        ranks[order] = np.arange(1, len(values) + 1)
        out[valid, j] = ranks / (len(values) + 1)

    return out


# --- pairs ------------------------------------------------------------------------


def pair_geometry(nodes: pl.DataFrame) -> pl.DataFrame:
    """Every ordered pair (i, j), i ≠ j, with its geometry.

    ``nodes``: ``index`` (matrix column), ``stable_group``, ``latitude``,
    ``longitude``, ``prevailing_from_deg`` (SIGEL, D-007).

    Columns: ``i``, ``j``, ``distance_km``; ``axis_angle_deg`` (0–90: angle between
    the line i–j and j's prevailing wind axis, 0 along the wind, 90 across);
    ``along_km`` and ``across_km`` (the distance split on that axis); ``upwind``
    (i lies upwind of j: the bearing i → j points where j's wind blows to, within
    90°).
    """
    pairs = (
        nodes.join(nodes, how="cross", suffix="_j")
        .filter(pl.col("index") != pl.col("index_j"))
        .rename({"index": "i", "index_j": "j"})
    )
    bearing = bearing_deg(
        pl.col("latitude"),
        pl.col("longitude"),
        pl.col("latitude_j"),
        pl.col("longitude_j"),
    )
    to_wind = angle_difference_deg(
        bearing, (pl.col("prevailing_from_deg_j") + 180) % 360
    )
    axis = pl.min_horizontal(to_wind, 180 - to_wind)

    return pairs.select(
        "i",
        "j",
        haversine_km(
            pl.col("latitude"),
            pl.col("longitude"),
            pl.col("latitude_j"),
            pl.col("longitude_j"),
        ).alias("distance_km"),
        axis.alias("axis_angle_deg"),
        (to_wind < 90).alias("upwind"),
    ).with_columns(
        (pl.col("distance_km") * pl.col("axis_angle_deg").radians().cos()).alias(
            "along_km"
        ),
        (pl.col("distance_km") * pl.col("axis_angle_deg").radians().sin()).alias(
            "across_km"
        ),
    )


def pair_values(matrix: np.ndarray, pairs: pl.DataFrame) -> np.ndarray:
    """``matrix[i, j]`` for every row of ``pairs``, as ``[P]``."""
    return matrix[pairs["i"].to_numpy(), pairs["j"].to_numpy()]


# --- decay kernels ----------------------------------------------------------------


@dataclass(frozen=True)
class Kernel:
    """A decay family ``y = f(d, *params)``, d in km, with fitting hints."""

    name: str
    f: Callable[..., np.ndarray]
    p0: tuple[float, ...]
    lower: tuple[float, ...]
    upper: tuple[float, ...]


def _linear(d, a, b):
    return np.maximum(a - b * d, 0.0)


def _exponential(d, a, length):
    return a * np.exp(-d / length)


def _gaussian(d, a, length):
    return a * np.exp(-((d / length) ** 2))


def _stretched(d, a, length, p):
    return a * np.exp(-((d / length) ** p))


def _power(d, a, length, p):
    return a * (1 + d / length) ** (-p)


def _exponential_floor(d, a, length, c):
    return c + a * np.exp(-d / length)


# Starting points and bounds: amplitude ≤ 1 (a correlation), lengths 1–5,000 km,
# exponents 0.1–4. Generous: they keep the optimiser in a physical range, not near
# the answer.
KERNELS: tuple[Kernel, ...] = (
    Kernel("linear", _linear, (0.8, 0.001), (0.0, 0.0), (1.0, 1.0)),
    Kernel("exponential", _exponential, (0.8, 200.0), (0.0, 1.0), (1.0, 5000.0)),
    Kernel("gaussian", _gaussian, (0.8, 200.0), (0.0, 1.0), (1.0, 5000.0)),
    Kernel(
        "stretched exponential",
        _stretched,
        (0.8, 200.0, 1.0),
        (0.0, 1.0, 0.1),
        (1.0, 5000.0, 4.0),
    ),
    Kernel("power law", _power, (0.8, 100.0, 1.0), (0.0, 1.0, 0.1), (1.0, 5000.0, 4.0)),
    Kernel(
        "exponential + floor",
        _exponential_floor,
        (0.8, 200.0, 0.0),
        (0.0, 1.0, -1.0),
        (1.0, 5000.0, 1.0),
    ),
)


def fit_kernel(kernel: Kernel, d: np.ndarray, y: np.ndarray) -> np.ndarray | None:
    """Least-squares parameters of ``kernel`` on (d, y), or None if it fails."""
    try:
        params, _ = curve_fit(
            kernel.f,
            d,
            y,
            p0=kernel.p0,
            bounds=(kernel.lower, kernel.upper),
            maxfev=20_000,
        )
    except (RuntimeError, ValueError):
        logger.debug("kernel %s did not converge", kernel.name)
        return None
    return params


def monotone_decay(d: np.ndarray, y: np.ndarray) -> IsotonicRegression:
    """Best non-increasing curve through (d, y): the reference no family can beat
    on the data it is fitted to."""
    return IsotonicRegression(increasing=False, out_of_bounds="clip").fit(d, y)


def node_folds(n: int, k: int, seed: int) -> np.ndarray:
    """``[n]`` fold of each node, 0…k−1, balanced and shuffled with ``seed``."""
    rng = np.random.default_rng(seed)
    return rng.permutation(np.arange(n) % k)


def cross_validated_kernels(
    d: np.ndarray,
    y: np.ndarray,
    i: np.ndarray,
    j: np.ndarray,
    folds: np.ndarray,
    kernels: Sequence[Kernel] = KERNELS,
) -> pl.DataFrame:
    """Held-out error of each kernel and of the monotone reference, by node fold.

    Pairs sharing a node are not independent, so a fold holds out whole nodes: its
    test pairs are those touching a held-out node, and the fit uses only pairs
    among the other nodes.

    Args:
        d, y, i, j: ``[P]`` distance (km), value, and node indices of each pair.
        folds: ``[N]`` fold of each node (:func:`node_folds`).

    Returns:
        One row per kernel and fold: ``kernel``, ``fold``, ``test_pairs``,
        ``rmse``; plus ``params`` (the fit's parameters, as a list).
    """
    rows = []
    for fold in np.unique(folds):
        held = np.isin(i, np.flatnonzero(folds == fold)) | np.isin(
            j, np.flatnonzero(folds == fold)
        )
        train, test = ~held, held
        candidates: list[tuple[str, Callable[[np.ndarray], np.ndarray], list]] = []
        reference = monotone_decay(d[train], y[train])
        candidates.append(("monotone (reference)", reference.predict, []))
        for kernel in kernels:
            params = fit_kernel(kernel, d[train], y[train])
            if params is not None:
                candidates.append(
                    (
                        kernel.name,
                        lambda x, k=kernel, p=params: k.f(x, *p),
                        list(params),
                    )
                )
        for name, predict, params in candidates:
            error = predict(d[test]) - y[test]
            rows.append(
                {
                    "kernel": name,
                    "fold": int(fold),
                    "test_pairs": int(test.sum()),
                    "rmse": float(np.sqrt(np.mean(error**2))),
                    "params": params,
                }
            )

    return pl.DataFrame(rows)


def kernel_summary(cv: pl.DataFrame) -> pl.DataFrame:
    """Mean held-out RMSE per kernel, its spread over folds, and the gap to the
    monotone reference (positive: worse than the best possible decreasing curve)."""
    reference = cv.filter(pl.col("kernel") == "monotone (reference)").select(
        "fold", pl.col("rmse").alias("reference")
    )
    return (
        cv.join(reference, on="fold")
        .group_by("kernel")
        .agg(
            pl.col("rmse").mean().alias("rmse"),
            pl.col("rmse").std().alias("rmse_sd"),
            (pl.col("rmse") - pl.col("reference")).mean().alias("gap_to_reference"),
            pl.len().alias("folds"),
        )
        .sort("rmse")
    )


# --- loading ----------------------------------------------------------------------


def train_matrices(
    paths: DataPaths, groups: Sequence[str], end: datetime
) -> tuple[pl.Series, dict[str, np.ndarray]]:
    """Hourly ``[T, N]`` matrices of the train period, ``groups`` order.

    Keys: ``cf`` (``target_capacity_factor_train``: available power, so curtailment,
    which is not weather, does not enter), ``speed`` (ERA5 100 m, m/s), ``u`` and
    ``v`` (m/s, eastward and northward). Inactive or masked hours are NaN. Returns
    the hour labels (``[T]``, every train hour) and the matrices.
    """
    reader = LayerReader(paths)
    in_train = (pl.col(TIME) <= end) & pl.col(GROUP).is_in(list(groups))
    target = (
        reader.silver("node_hour", [GROUP, TIME, "target_capacity_factor_train"])
        .filter(in_train)
        .collect(engine="streaming")
    )
    weather = (
        reader.silver("node_weather_hour", [GROUP, TIME, "u100", "v100"])
        .filter(in_train)
        .with_columns(era5_speed().alias("speed"))
        .collect(engine="streaming")
    )
    times = weather.select(TIME).unique().sort(TIME)[TIME]

    matrices = {
        "cf": hour_matrix(target, "target_capacity_factor_train", groups, times),
        "speed": hour_matrix(weather, "speed", groups, times),
        "u": hour_matrix(weather, "u100", groups, times),
        "v": hour_matrix(weather, "v100", groups, times),
    }
    logger.info("train matrices: %d hours × %d groups", len(times), len(groups))
    return times, matrices


def limited_share_matrix(
    paths: DataPaths, groups: Sequence[str], times: pl.Series, end: datetime
) -> np.ndarray:
    """``[T, N]`` share of each group's capacity under curtailment (0–1) per train
    hour (``times``, ``groups`` order); NaN where the group has no row."""
    frame = (
        LayerReader(paths)
        .silver("node_hour", [GROUP, TIME, "limited_share"])
        .filter((pl.col(TIME) <= end) & pl.col(GROUP).is_in(list(groups)))
        .collect(engine="streaming")
    )

    return hour_matrix(frame, "limited_share", groups, times)


# --- regimes and the daily cycle --------------------------------------------------


def speed_terciles(speed: np.ndarray) -> np.ndarray:
    """``[T]`` regime of each hour, 0 (weak) to 2 (strong), from the mean ERA5
    speed over all groups; −1 where no group has a value.

    One regime per hour for the whole region: the trade-wind strength varies on
    a scale larger than the region (the floor of the decay), so a regional mean
    describes it.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        regional = np.nanmean(speed, axis=1)
    valid = ~np.isnan(regional)
    edges = np.quantile(regional[valid], [1 / 3, 2 / 3])
    regime = np.digitize(regional, edges)

    return np.where(valid, regime, -1)


def diurnal_peak_hour(x: np.ndarray, hour: np.ndarray) -> np.ndarray:
    """``[N]`` local hour (0–23) at which each column's mean daily cycle peaks."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        cycle = np.stack([np.nanmean(x[hour == h], axis=0) for h in range(24)])

    return np.nanargmax(np.nan_to_num(cycle, nan=-np.inf), axis=0)


def circular_hour_difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``b − a`` in hours on the 24 h clock, in (−12, 12]."""
    d = (np.asarray(b) - np.asarray(a)) % 24
    return np.where(d > 12, d - 24, d)


# --- distance to the coast ------------------------------------------------------


def sea_cells(paths: DataPaths, source: str, instant: datetime) -> pl.DataFrame:
    """ERA5 cells of ``source`` that are open sea at ``instant``: ``latitude``,
    ``longitude``.

    ERA5's forecast surface roughness ``fsr`` is about 1e-4 m over open sea and
    0.01 m or more over land (dunes and bare soil are the smoothest land). The land-
    sea mask itself was not downloaded; roughness separates the two well enough at
    the grid's 0.25° (about 28 km), which bounds the precision anyway.
    """
    return (
        LayerReader(paths)
        .bronze(source, ["valid_time", "latitude", "longitude", "fsr"])
        .filter(pl.col("valid_time") == instant)
        .filter(pl.col("fsr") < SEA_ROUGHNESS_M)
        .select("latitude", "longitude")
        .collect(engine="streaming")
    )


SEA_ROUGHNESS_M = 0.001


def coast_distance_km(nodes: pl.DataFrame, sea: pl.DataFrame) -> np.ndarray:
    """``[N]`` distance (km) from each node to the nearest sea cell's centre.

    ``nodes`` in matrix order, with ``latitude`` and ``longitude``.
    """
    return (
        nodes.select(pl.int_range(pl.len()).alias("k"), "latitude", "longitude")
        .join(sea.rename({"latitude": "sea_lat", "longitude": "sea_lon"}), how="cross")
        .with_columns(
            haversine_km(
                pl.col("latitude"),
                pl.col("longitude"),
                pl.col("sea_lat"),
                pl.col("sea_lon"),
            ).alias("km")
        )
        .group_by("k")
        .agg(pl.col("km").min())
        .sort("k")["km"]
        .to_numpy()
    )


# --- predictive gain --------------------------------------------------------------


def lagged(x: np.ndarray, lag: int) -> np.ndarray:
    """``[T]`` series shifted so row t holds x[t − lag] (NaN where out of range)."""
    out = np.full(x.shape, np.nan)
    if lag >= 0:
        out[lag:] = x[: len(x) - lag]
    else:
        out[:lag] = x[-lag:]
    return out


@dataclass(frozen=True)
class GainSetup:
    """What a predictive-gain comparison uses.

    ``own_lags`` / ``cross_lags``: hours back of the target node's and the source
    node's anomaly used as predictors (0 = the forecast origin). ``split``: share
    of train hours, from the start, used to fit; the rest scores. The scored rows
    start ``horizon`` hours after the split, so no target is inside the fit.
    """

    own_lags: tuple[int, ...]
    cross_lags: tuple[int, ...]
    split: float
    seed: int


def pair_gain(
    x: np.ndarray,
    i: int,
    j: int,
    horizon: int,
    hour: np.ndarray,
    setup: GainSetup,
) -> dict[str, float]:
    """Held-out R² gained by adding node i's past to node j's own, at ``horizon``.

    Target: ``x[t + horizon, j]``. Own model: j's anomalies at ``own_lags``; full
    model: those plus i's at ``cross_lags``. Each is fitted twice, by least squares
    and by gradient boosting (which also sees the local hour, so it may model how
    persistence changes through the day); both use the same complete rows. Only
    data up to t enter the predictors (no leakage within the pair).

    Returns ``rows`` (scored), ``r2_own_linear``, ``gain_linear``,
    ``r2_own_boost`` and ``gain_boost``; NaN if too few rows.
    """
    target = lagged(x[:, j], -horizon)
    own = np.column_stack([lagged(x[:, j], k) for k in setup.own_lags])
    cross = np.column_stack([lagged(x[:, i], k) for k in setup.cross_lags])
    complete = ~(
        np.isnan(target) | np.isnan(own).any(axis=1) | np.isnan(cross).any(axis=1)
    )
    cut = int(len(target) * setup.split)
    fit = complete & (np.arange(len(target)) < cut)
    score = complete & (np.arange(len(target)) >= cut + horizon)
    out = {"rows": float(score.sum())}
    if fit.sum() < MIN_GAIN_ROWS or score.sum() < MIN_GAIN_ROWS:
        return out | dict.fromkeys(
            ("r2_own_linear", "gain_linear", "r2_own_boost", "gain_boost"), np.nan
        )

    for name, make, extra in (
        ("linear", LinearRegression, None),
        ("boost", lambda: _booster(setup.seed), hour[:, None]),
    ):
        r2 = {}
        for label, features in (("own", own), ("full", np.hstack([own, cross]))):
            if extra is not None:
                features = np.hstack([features, extra])
            model = make().fit(features[fit], target[fit])
            r2[label] = r2_score(target[score], model.predict(features[score]))
        out[f"r2_own_{name}"] = r2["own"]
        out[f"gain_{name}"] = r2["full"] - r2["own"]

    return out


# Fewer rows than about a month of hours give an R² too noisy to compare.
MIN_GAIN_ROWS = 720


def _booster(seed: int) -> HistGradientBoostingRegressor:
    # Early stopping on an internal 10% split keeps each fit short and avoids
    # tuning per pair; the comparison is relative (own vs full, same settings).
    return HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.1, early_stopping=True, random_state=seed
    )


def stratified_pairs(
    pairs: pl.DataFrame, bins_km: Sequence[float], per_stratum: int, seed: int
) -> pl.DataFrame:
    """A sample of ordered pairs, ``per_stratum`` per distance bin and direction
    class (``along_upwind``, ``along_downwind``, ``across``; oblique pairs left
    out), so short and long, upwind and downwind pairs are all represented.

    ``pairs``: :func:`pair_geometry`. Adds ``direction`` and ``distance_bin``.
    """
    labelled = pairs.with_columns(
        direction_class().alias("direction"),
        pl.col("distance_km")
        .bin_intervals(list(bins_km), labels=bin_labels(bins_km), right_closed=True)
        .cast(pl.String)
        .alias("distance_bin"),
    ).filter(
        pl.col("direction").is_not_null()
        & pl.col("distance_km").is_between(bins_km[0], bins_km[-1], closed="right")
    )
    return (
        labelled.with_columns(pl.int_range(pl.len()).shuffle(seed).alias("_order"))
        .sort("_order")
        .group_by("distance_bin", "direction", maintain_order=True)
        .head(per_stratum)
        .drop("_order")
        .sort("distance_bin", "direction", "i", "j")
    )


def bin_labels(edges_km: Sequence[float]) -> list[str]:
    """Labels for the bins of ``bin_intervals(edges, right_closed=True)``: one
    below the first edge, one between each pair, one above the last."""
    inner = [f"{a:g}–{b:g} km" for a, b in zip(edges_km, edges_km[1:], strict=False)]
    return [f"≤ {edges_km[0]:g} km", *inner, f"> {edges_km[-1]:g} km"]


# Pairs within this angle of the wind axis count as along it; beyond 90° minus it,
# as across. 30° splits the axis into thirds.
AXIS_TOLERANCE_DEG = 30.0


def direction_class() -> pl.Expr:
    """``along_upwind`` / ``along_downwind`` / ``across``, or null (oblique), from
    :func:`pair_geometry`'s columns."""
    along = pl.col("axis_angle_deg") < AXIS_TOLERANCE_DEG
    across = pl.col("axis_angle_deg") > 90 - AXIS_TOLERANCE_DEG
    return (
        pl.when(along & pl.col("upwind"))
        .then(pl.lit("along_upwind"))
        .when(along)
        .then(pl.lit("along_downwind"))
        .when(across)
        .then(pl.lit("across"))
    )


# --- notebook queries -------------------------------------------------------------


def northeast_nodes(paths: DataPaths, region: str) -> pl.DataFrame:
    """Groups of ``region`` with a position: ``stable_group``, ``state``,
    ``latitude``, ``longitude``, ``prevailing_from_deg``, sorted by group."""
    return (
        LayerReader(paths)
        .silver(
            "nodes",
            [GROUP, "region", "state", "latitude", "longitude", "prevailing_from_deg"],
        )
        .filter((pl.col("region") == region) & pl.col("latitude").is_not_null())
        .drop("region")
        .sort(GROUP)
        .collect()
    )


def drop_inactive(
    nodes: pl.DataFrame, matrices: dict[str, np.ndarray], key: str = "cf"
) -> tuple[pl.DataFrame, dict[str, np.ndarray]]:
    """Keep the groups with at least one ``key`` value, and number them.

    ``nodes`` in the matrices' column order. Returns the nodes with an ``index``
    (Int64, the new column) and every matrix restricted to those columns.
    """
    active = ~np.all(np.isnan(matrices[key]), axis=0)
    logger.info(
        "groups: %d with a value of %s, %d without (dropped)",
        active.sum(),
        key,
        (~active).sum(),
    )
    kept = (
        nodes.filter(pl.Series(active))
        .with_row_index("index")
        .with_columns(pl.col("index").cast(pl.Int64))
    )
    return kept, {name: m[:, active] for name, m in matrices.items()}


def with_correlations(
    pairs: pl.DataFrame,
    x: np.ndarray,
    max_lag: int,
    tag: str,
    source_hours: np.ndarray | None = None,
) -> pl.DataFrame:
    """Add ``r0_<tag>`` (zero lag), ``peak_<tag>`` and ``lag_<tag>`` (highest
    correlation over −max_lag…max_lag hours and its lag; positive: i leads j).

    ``x``: ``[T, N]`` anomalies; ``source_hours``: see :func:`lagged_correlations`.
    """
    corr = lagged_correlations(x, max_lag, source_hours=source_hours)
    lag, peak = peak_lag(corr, max_lag)

    return pairs.with_columns(
        pl.Series(f"r0_{tag}", pair_values(corr[max_lag], pairs)),
        pl.Series(f"peak_{tag}", pair_values(peak, pairs)),
        pl.Series(f"lag_{tag}", pair_values(lag, pairs)),
    )


def regime_kernel_fits(
    pairs: pl.DataFrame,
    variants: dict[str, np.ndarray],
    regime: np.ndarray,
    levels: dict[str, int],
) -> pl.DataFrame:
    """Exponential + floor fitted to the zero-lag correlation of each variant within
    each wind regime: ``variant``, ``regime``, ``a``, ``length_km``, ``floor``.

    ``pairs``: unordered pairs (``i < j``, ``distance_km``); ``variants``: name to
    ``[T, N]`` anomalies; ``regime``: ``[T]`` as :func:`speed_terciles`; ``levels``:
    regime name to its code. ``a``, ``length_km`` and ``floor`` are null where the
    fit fails.
    """
    kernel = next(k for k in KERNELS if k.name == "exponential + floor")
    rows = []
    for name, x in variants.items():
        for label, level in levels.items():
            corr = lagged_correlations(x, 0, source_hours=regime == level)
            r = pair_values(corr[0], pairs)
            ok = ~np.isnan(r)
            params = fit_kernel(kernel, pairs["distance_km"].to_numpy()[ok], r[ok])
            a, length, floor = (None, None, None) if params is None else params
            rows.append(
                {
                    "variant": name,
                    "regime": label,
                    "a": a,
                    "length_km": length,
                    "floor": floor,
                }
            )

    return pl.DataFrame(
        rows,
        schema_overrides={c: pl.Float64 for c in ("a", "length_km", "floor")},
    )


def axis_class() -> pl.Expr:
    """``along`` / ``across`` / null (oblique), ignoring which end is upwind."""
    return (
        pl.when(pl.col("axis_angle_deg") < AXIS_TOLERANCE_DEG)
        .then(pl.lit("along"))
        .when(pl.col("axis_angle_deg") > 90 - AXIS_TOLERANCE_DEG)
        .then(pl.lit("across"))
    )


def binned_medians(
    pairs: pl.DataFrame,
    columns: Sequence[str],
    edges_km: Sequence[float],
    by: Sequence[str] = (),
) -> pl.DataFrame:
    """Median of each column per distance bin (and ``by``), with the pair count."""
    labels = bin_labels(edges_km)
    return (
        pairs.with_columns(
            pl.col("distance_km")
            .bin_intervals(list(edges_km), labels=labels, right_closed=True)
            .alias("distance_bin")
        )
        .group_by("distance_bin", *by)
        .agg(pl.len().alias("pairs"), *[pl.col(c).median() for c in columns])
        .sort("distance_bin", *by)
    )


def kernel_comparison(
    pairs: pl.DataFrame, columns: Sequence[str], folds: np.ndarray
) -> pl.DataFrame:
    """:func:`kernel_summary` for each column of ``pairs`` (unordered pairs: a
    zero-lag correlation is symmetric), plus ``params``: each kernel's parameters
    fitted on every pair (a, ℓ in km, then p or the floor)."""
    out = []
    for column in columns:
        s = pairs.filter(pl.col(column).is_not_nan())
        d, y = s["distance_km"].to_numpy(), s[column].to_numpy()
        cv = cross_validated_kernels(d, y, s["i"].to_numpy(), s["j"].to_numpy(), folds)
        params = {k.name: fit_kernel(k, d, y) for k in KERNELS}
        out.append(
            kernel_summary(cv).with_columns(
                pl.lit(column).alias("series"),
                pl.col("kernel")
                .replace_strict(
                    {k: None if p is None else list(p) for k, p in params.items()},
                    default=None,
                    return_dtype=pl.List(pl.Float64),
                )
                .alias("params"),
            )
        )

    return pl.concat(out).select(
        "series", "kernel", "rmse", "rmse_sd", "gap_to_reference", "params"
    )


def lag_regression(pairs: pl.DataFrame, lag_column: str) -> dict[str, float]:
    """Least squares ``lag = a + b·along/100 km + c·Δpeak`` over ``pairs``.

    ``along`` is signed: positive when i is upwind of j. ``Δpeak`` is
    ``d_phase``, the hours from i's daily peak to j's. b (hours per 100 km) is
    transport; c (hours per hour) is the daily cycle passing for transport.
    """
    s = (
        pairs.with_columns(
            pl.when(pl.col("upwind"))
            .then(pl.col("along_km"))
            .otherwise(-pl.col("along_km"))
            .alias("signed_along_km")
        )
        .drop_nulls(["signed_along_km", "d_phase", lag_column])
        .filter(pl.col(lag_column).is_not_nan())
    )
    a = np.column_stack(
        [
            np.ones(s.height),
            s["signed_along_km"].to_numpy() / 100,
            s["d_phase"].to_numpy(),
        ]
    )
    coef, *_ = np.linalg.lstsq(a, s[lag_column].to_numpy().astype(float))

    return {
        "pairs": s.height,
        "intercept_h": coef[0],
        "h_per_100km": coef[1],
        "h_per_peak_hour": coef[2],
    }


def gain_table(
    x: np.ndarray,
    hour: np.ndarray,
    pairs: pl.DataFrame,
    horizons: Sequence[int],
    setup: GainSetup,
) -> pl.DataFrame:
    """:func:`pair_gain` for every row of ``pairs`` and horizon: ``pairs``'
    columns, ``horizon``, then the gain columns."""
    rows = []
    for pair in pairs.iter_rows(named=True):
        for h in horizons:
            gain = pair_gain(x, pair["i"], pair["j"], h, hour, setup)
            rows.append(pair | {"horizon": h} | gain)
    logger.info("predictive gain: %d pairs × %d horizons", pairs.height, len(horizons))

    return pl.DataFrame(rows)


def reversed_pairs(sample: pl.DataFrame, pairs: pl.DataFrame) -> pl.DataFrame:
    """The rows of ``pairs`` that are ``sample``'s pairs with source and target
    swapped, with their own geometry (the angle is to the new target's wind)."""
    swapped = sample.select(pl.col("j").alias("i"), pl.col("i").alias("j"))
    return pairs.join(swapped, on=["i", "j"])
