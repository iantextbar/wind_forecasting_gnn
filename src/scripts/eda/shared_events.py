"""Shared curtailment and simultaneous input gaps (``15_shared_curtailment_and_gaps``).

Three questions about events that hit several groups at once:

1. Do curtailment limits co-occur across groups by grid area (state) more than their
   weather explains, and does a neighbour's limit at t predict a group's own limit at
   t + h beyond its own past and its own ERA5 wind? A graph that reads neighbours'
   curtailed output could otherwise learn to spread curtailment instead of wind,
   confounding the edge comparison (D-037).
2. Does a limit persist differently by its reason (CNF, ENE, REL)? If so the reason
   carries information ``limited_share`` lacks (D-018, D-038).
3. Are input gaps (null ``input_capacity_factor``) independent across groups, or do
   they come in outages that hit many groups in the same hour?

Matrices are ``[T, N]`` (consecutive train hours × groups) with NaN where a value is
unknown or the group is inactive. Binary indicators are 1.0 / 0.0 / NaN. Train only
for anything that shapes the model (D-031); the per-split counts are quality checks.
Queries select columns up front and never group a large table by (entity, time):
the limited half-hours (≈0.8M train rows) and the unknown-curtailment hours (≈0.1M)
are the only tables aggregated by (group, hour), after filtering.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from scripts.eda.silver import hour_of_half_hour, pairwise_corr, scan, split_of
from scripts.eda.spatial_decay import lagged
from scripts.silver.nodes import GROUP, NODE
from scripts.silver.time import HOUR, ONS_TIME_ZONE, TIME
from scripts.utils.paths import DataPaths

logger = logging.getLogger(__name__)

# Reason codes of ``ons_node_halfhour.reason`` (``cod_razaorestricao``) found in the
# silver table: REL external electrical unavailability, CNF reliability
# requirements, ENE energy (oversupply). PAR (access terms) is in ONS's dictionary
# but never appears. The order breaks ties when a group-hour holds two reasons.
REASONS = ("CNF", "ENE", "REL")
# Integer codes of the reason matrices: 0 = not limited; NaN = unknown.
REASON_CODES = {reason: k + 1 for k, reason in enumerate(REASONS)}
NOT_LIMITED_CODE = 0


# --- reading ----------------------------------------------------------------------


def reason_by_group_hour(
    halfhours: pl.LazyFrame, members: pl.LazyFrame, end: datetime
) -> pl.DataFrame:
    """Limited half-hours per group, hour and reason, up to ``end`` (UTC label).

    ``halfhours``: ``node``, ``time`` (half-hour end), ``limited``, ``reason``;
    ``members``: ``node`` → ``stable_group``. A half-hour belongs to the hour whose
    label is the next full hour (D-038). Columns ``stable_group``, ``time`` (hour
    end), ``reason``, ``halfhours`` (limited half-hours over the group's nodes).
    Only limited rows are kept before grouping, so the frame stays small.
    """
    return (
        halfhours.filter(pl.col("limited") & (pl.col(TIME) <= end))
        .select(NODE, hour_of_half_hour().alias(TIME), "reason")
        .join(members, on=NODE, how="inner")
        .group_by(GROUP, TIME, "reason")
        .agg(pl.len().alias("halfhours"))
        .sort(GROUP, TIME, "reason")
        .collect(engine="streaming")
    )


def train_reason_hours(paths: DataPaths, end: datetime) -> pl.DataFrame:
    """:func:`reason_by_group_hour` on silver ``ons_node_halfhour``."""
    return reason_by_group_hour(
        scan(paths, "ons_node_halfhour", [NODE, TIME, "limited", "reason"]),
        scan(paths, "node_members", [NODE, GROUP]),
        end,
    )


def dominant_reason(reasons: pl.DataFrame) -> pl.DataFrame:
    """One reason per (group, hour): the one with most limited half-hours.

    Ties (two members, or two half-hours with different reasons) go to the
    first reason in ``REASONS``. Columns ``stable_group``, ``time``, ``reason``,
    ``reason_code`` (``REASON_CODES``; null for a code outside ``REASONS``).
    """
    priority = pl.col("reason").replace_strict(
        REASON_CODES, default=len(REASONS) + 1, return_dtype=pl.Int64
    )
    return (
        reasons.sort(
            [GROUP, TIME, "halfhours", priority], descending=[False, False, True, False]
        )
        .group_by(GROUP, TIME, maintain_order=True)
        .first()
        .select(
            GROUP,
            TIME,
            "reason",
            pl.col("reason")
            .replace_strict(REASON_CODES, default=None, return_dtype=pl.Int64)
            .alias("reason_code"),
        )
    )


def unknown_curtailment_hours(
    node_hours: pl.LazyFrame, members: pl.LazyFrame, end: datetime
) -> pl.DataFrame:
    """Group-hours up to ``end`` where some member has no curtailment record.

    ``node_hours``: ``node``, ``time``, ``curtailment_known`` (``ons_node_hour``).
    ``limited_share`` counts an unknown half-hour as unlimited (D-038), which would
    count as "not limited" in a co-occurrence; these hours are set unknown instead
    unless another member is limited. Columns ``stable_group``, ``time``.
    """
    return (
        node_hours.filter(~pl.col("curtailment_known") & (pl.col(TIME) <= end))
        .select(NODE, TIME)
        .join(members, on=NODE, how="inner")
        .select(GROUP, TIME)
        .unique()
        .sort(GROUP, TIME)
        .collect(engine="streaming")
    )


def train_unknown_hours(paths: DataPaths, end: datetime) -> pl.DataFrame:
    """:func:`unknown_curtailment_hours` on silver ``ons_node_hour``."""
    return unknown_curtailment_hours(
        scan(paths, "ons_node_hour", [NODE, TIME, "curtailment_known"]),
        scan(paths, "node_members", [NODE, GROUP]),
        end,
    )


def reason_shares(halfhours: pl.LazyFrame) -> pl.DataFrame:
    """Limited ONS-node half-hours per split and reason (a quality check).

    ``halfhours``: ``time``, ``limited``, ``reason``. Columns ``split``, ``reason``,
    ``halfhours``, ``share_of_limited``, ``share_of_known`` (of half-hours with a
    curtailment record). Unknown (null ``limited``) half-hours count in neither.
    """
    counts = (
        halfhours.filter(pl.col("limited").is_not_null())
        .with_columns(split_of())
        .group_by("split", "limited", "reason")
        .agg(pl.len().alias("halfhours"))
        .collect(engine="streaming")
    )
    known = counts.group_by("split").agg(pl.col("halfhours").sum().alias("known"))

    return (
        counts.filter(pl.col("limited"))
        .join(known, on="split")
        .with_columns(
            (pl.col("halfhours") / pl.col("halfhours").sum().over("split")).alias(
                "share_of_limited"
            ),
            (pl.col("halfhours") / pl.col("known")).alias("share_of_known"),
        )
        .select("split", "reason", "halfhours", "share_of_limited", "share_of_known")
        .sort("split", "reason")
    )


def node_rule_counts_by_hour(node_hours: pl.LazyFrame, end: datetime) -> pl.DataFrame:
    """Per hour up to ``end``: ONS nodes in their span and how many fail each causal
    input rule (D-032/D-038), to see which rule makes simultaneous input gaps.

    ``node_hours``: ``ons_node_hour`` with ``time``, ``row_present``,
    ``input_valid``, ``zero_without_cause``, ``stuck_value_causal``,
    ``above_capacity_causal``, ``capacity_missing``. Grouped by hour only.
    """
    rules = (
        "zero_without_cause",
        "stuck_value_causal",
        "above_capacity_causal",
        "capacity_missing",
    )
    return (
        node_hours.filter(pl.col(TIME) <= end)
        .group_by(TIME)
        .agg(
            pl.len().alias("nodes"),
            (~pl.col("row_present")).sum().alias("row_missing"),
            (~pl.col("input_valid")).sum().alias("input_invalid"),
            *(pl.col(rule).sum().alias(rule) for rule in rules),
        )
        .sort(TIME)
        .collect(engine="streaming")
    )


def hourly_null_counts(hours: pl.LazyFrame) -> pl.DataFrame:
    """Per hour: active groups, those with a null input, and those with no member
    published (every split; for the quality check of input gaps).

    ``hours``: ``node_hour`` with ``time``, ``members_expected``,
    ``members_published``, ``input_capacity_factor``. Grouped by hour only.
    """
    return (
        hours.filter(pl.col("members_expected") > 0)
        .group_by(TIME)
        .agg(
            pl.len().alias("active"),
            pl.col("input_capacity_factor").is_null().sum().alias("null_input"),
            (pl.col("members_published") == 0).sum().alias("none_published"),
        )
        .with_columns(split_of())
        .sort(TIME)
        .collect(engine="streaming")
    )


# --- matrices ----------------------------------------------------------------------


def limited_indicator(
    limited_share: np.ndarray, unknown: np.ndarray, active: np.ndarray
) -> np.ndarray:
    """1.0 where limited, 0.0 where known unlimited, NaN otherwise. ``[T, N]``.

    ``limited_share`` (NaN where null or inactive); ``unknown`` (bool, some member
    without a curtailment record); ``active`` (bool). A limit seen on one member
    is kept even if another member's record is missing.
    """
    out = np.where(limited_share > 0, 1.0, 0.0)
    out[np.isnan(limited_share) | ~active] = np.nan
    out[unknown & (out == 0)] = np.nan
    return out


def reason_indicators(limited: np.ndarray, codes: np.ndarray) -> dict[str, np.ndarray]:
    """Per reason, 1.0 where the group-hour is limited for that reason, else 0.0.

    ``limited`` from :func:`limited_indicator`; ``codes`` ``[T, N]``: the dominant
    reason code (NaN where none). Unknown stays NaN; a limited hour without a code
    is NaN for every reason (cannot be assigned).
    """
    out = {}
    for reason, code in REASON_CODES.items():
        x = np.where(codes == code, 1.0, 0.0)
        x[np.isnan(limited)] = np.nan
        x[(limited == 1) & np.isnan(codes)] = np.nan
        out[reason] = x
    return out


def reason_code_matrix(limited: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """``[T, N]`` 0 (not limited), ``REASON_CODES`` (limited), NaN (unknown, or
    limited without a reason)."""
    out = np.where(limited == 1, codes, float(NOT_LIMITED_CODE))
    out[np.isnan(limited)] = np.nan
    return out


# --- Q1: co-occurrence ---------------------------------------------------------------


def binary_pair_stats(x: np.ndarray, min_count: int) -> dict[str, np.ndarray]:
    """Pairwise statistics of a binary ``[T, N]`` matrix (1.0 / 0.0 / NaN).

    Each pair uses the hours both columns have. Returns ``[N, N]`` arrays:
    ``shared`` (hours), ``phi`` (Pearson r of the indicators), ``p_given``
    (``[i, j]``: P(j = 1 | i = 1)), ``lift`` (P(both) / (P(i) · P(j)); 1 when
    independent). NaN where fewer than ``min_count`` hours are shared or a column
    is constant over them.
    """
    present = (~np.isnan(x)).astype(np.float64)
    ones = np.nan_to_num(x)

    shared = present.T @ present
    both = ones.T @ ones
    count_i = ones.T @ present  # [i, j]: hours with i = 1 among those shared with j
    with np.errstate(divide="ignore", invalid="ignore"):
        p_given = both / count_i
        lift = both * shared / (count_i * count_i.T)
    out = {
        "shared": shared,
        "phi": pairwise_corr(x, min_count),
        "p_given": p_given,
        "lift": lift,
    }
    for name in ("p_given", "lift"):
        out[name][shared < min_count] = np.nan
        out[name][~np.isfinite(out[name])] = np.nan
    return out


def hourly_counts(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per row of a binary ``[T, N]``: columns present and columns equal to 1."""
    present = (~np.isnan(x)).sum(axis=1)
    return present, np.nansum(x, axis=1).astype(np.int64)


def cell_rates(x: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """Each column's mean of ``x`` within its cells, ``[T, N]``.

    ``x`` binary ``[T, N]`` (NaN skipped); ``keys`` ``[T, N]`` non-negative int
    cell labels (or ``[T, 1]``, shared by every column). A cell's rate is the share
    of 1.0 among that column's rows with that key; NaN where ``x`` is NaN.
    """
    keys = np.broadcast_to(keys, x.shape)
    cells = int(keys.max()) + 1
    out = np.full(x.shape, np.nan)
    for n in range(x.shape[1]):
        ok = ~np.isnan(x[:, n])
        hits = np.bincount(keys[ok, n], weights=x[ok, n], minlength=cells)
        count = np.bincount(keys[ok, n], minlength=cells)
        with np.errstate(divide="ignore", invalid="ignore"):
            rate = hits / count
        out[ok, n] = rate[keys[ok, n]]
    return out


def expected_limits(
    limited: np.ndarray, speed: np.ndarray, hour: np.ndarray, speed_edges: np.ndarray
) -> np.ndarray:
    """Each group's train frequency of a limit given its own ERA5 speed bin and the
    local hour, ``[T, N]`` (NaN where ``limited`` or ``speed`` is NaN).

    Limits rise with wind and ENE limits follow daylight, so two groups with the
    same weather co-occur even if limits were set independently given the weather.
    Subtracting this expectation leaves the co-occurrence their weather and hour
    do not explain. ``speed`` in m/s; ``hour`` ``[T]`` (0–23); ``speed_edges``
    interior bin edges (m/s).
    """
    hours_per_day = 24
    bins = np.digitize(np.nan_to_num(speed), speed_edges)
    keys = bins * hours_per_day + hour[:, None]
    x = np.where(np.isnan(speed), np.nan, limited)
    return cell_rates(x, keys)


def trailing_mean(x: np.ndarray, window: int) -> np.ndarray:
    """``[T, N]``: mean of ``x`` over rows t − window + 1 … t that have a value.

    Uses only the past and the present row, so it is a valid input at origin t.
    NaN where none of those rows has a value.
    """
    present = ~np.isnan(x)
    sums = np.cumsum(np.where(present, x, 0.0), axis=0)
    counts = np.cumsum(present, axis=0).astype(np.float64)
    sums[window:] = sums[window:] - sums[:-window].copy()
    counts[window:] = counts[window:] - counts[:-window].copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(counts > 0, sums / counts, np.nan)


def with_states(pairs: pl.DataFrame, nodes: pl.DataFrame) -> pl.DataFrame:
    """``pairs`` (``i``, ``j``: matrix columns) with ``state_i``, ``state_j`` and
    ``same_state``. ``nodes``: ``index``, ``state``."""
    states = nodes.select("index", "state")
    return (
        pairs.join(states.rename({"index": "i", "state": "state_i"}), on="i")
        .join(states.rename({"index": "j", "state": "state_j"}), on="j")
        .with_columns((pl.col("state_i") == pl.col("state_j")).alias("same_state"))
    )


def month_index(times: pl.Series) -> np.ndarray:
    """``[T]`` months since the first, by the local month of each interval's start
    (end-labelled UTC ``times``): the key of month-blocked folds."""
    start = (times - HOUR).dt.convert_time_zone(ONS_TIME_ZONE)
    months = (start.dt.year().cast(pl.Int64) * 12 + start.dt.month()).to_numpy()
    return months - months.min()


def binned_medians(
    frame: pl.DataFrame,
    x: str,
    edges: Sequence[float],
    columns: Sequence[str],
    by: Sequence[str] = (),
) -> pl.DataFrame:
    """Rows and median of ``columns`` per bin ``[lo, hi)`` of ``x`` (and ``by``).

    ``bin`` is a label such as ``"0.8–0.9"``; rows outside the edges are dropped.
    """
    labels = [f"{lo:g}–{hi:g}" for lo, hi in zip(edges[:-1], edges[1:], strict=True)]
    index = pl.col(x).bin_intervals(list(edges[1:-1]), labels=False)
    return (
        frame.filter(pl.col(x).is_between(edges[0], edges[-1], closed="left"))
        .group_by(index.alias("bin_index"), *by)
        .agg(pl.len().alias("pairs"), *(pl.col(c).median() for c in columns))
        .with_columns(
            pl.col("bin_index")
            .replace_strict(dict(enumerate(labels)), return_dtype=pl.String)
            .alias("bin")
        )
        .sort("bin_index", *by)
        .select("bin", *by, "pairs", *columns)
    )


def adjacency(pairs: pl.DataFrame, n: int, max_km: float) -> np.ndarray:
    """``[n, n]`` bool: groups closer than ``max_km`` (symmetric, no self-loops).

    ``pairs``: ``i``, ``j`` (matrix columns, ordered or not) and ``distance_km``.
    """
    out = np.zeros((n, n), dtype=bool)
    close = pairs.filter(pl.col("distance_km") < max_km)
    i, j = close["i"].to_numpy(), close["j"].to_numpy()
    out[i, j] = out[j, i] = True
    np.fill_diagonal(out, False)
    return out


def same_key(keys: Sequence[str]) -> np.ndarray:
    """``[N, N]`` bool: the two groups share ``keys`` (state, region); no self."""
    k = np.asarray(keys)
    out = k[:, None] == k[None, :]
    np.fill_diagonal(out, False)
    return out


def neighbour_mean(x: np.ndarray, adjacency_matrix: np.ndarray) -> np.ndarray:
    """``[T, N]``: mean of ``x`` over each group's neighbours present that hour.

    ``adjacency_matrix[i, j]``: j is a neighbour of i. NaN where no neighbour has a
    value (or a group has none).
    """
    present = (~np.isnan(x)).astype(np.float64)
    a = adjacency_matrix.astype(np.float64).T  # column i lists i's neighbours
    with np.errstate(divide="ignore", invalid="ignore"):
        return (np.nan_to_num(x) @ a) / (present @ a)


# --- predictive tests (Q1, Q2) -------------------------------------------------------


@dataclass(frozen=True)
class PanelSetup:
    """Origins for a forecast of the limit at t + ``horizon_h``.

    ``own_lags_h``: own limit at t − k (k = 0 is the origin). ``daily_lag_h``: own
    limit at t + h − ``daily_lag_h`` (the same hour a day earlier, so the daily
    recurrence of ENE limits is a base feature; needs h ≤ ``daily_lag_h``).
    ``sample_rows`` origins are drawn at random (``seed``) to keep fits short.
    """

    horizon_h: int
    own_lags_h: tuple[int, ...]
    daily_lag_h: int
    sample_rows: int
    seed: int


def origin_panel(
    limited: np.ndarray,
    speed: np.ndarray,
    hour: np.ndarray,
    month_index: np.ndarray,
    features: Mapping[str, np.ndarray],
    setup: PanelSetup,
) -> pl.DataFrame:
    """A sample of (origin t, group) rows with the limit at t + h as target.

    ``limited``, ``speed`` (ERA5 100 m, m/s) and every ``features`` value are
    ``[T, N]``; ``hour`` and ``month_index`` are ``[T]`` (local hour; months since
    the start, the fold key). A row needs the target and the own limit at t.

    Columns: ``target``; ``own_lag_<k>``; ``own_daily`` (t + h − 24 h);
    ``speed_origin`` (t) and ``speed_target`` (t + h: the realised wind, the
    strongest weather control; used only to analyse, never a model input);
    ``hour_target``, ``hour_origin``; ``month_index`` (at t); ``group``; and each
    feature read at t. Inputs come from t or before, except ``speed_target``
    and the hour of the target, which are deterministic or weather (no limit after
    t enters).
    """
    h = setup.horizon_h
    target = lagged(limited, -h)
    ok = ~np.isnan(target) & ~np.isnan(limited)
    ok[: max(setup.own_lags_h)] = False
    t_idx, n_idx = np.nonzero(ok)

    rng = np.random.default_rng(setup.seed)
    if len(t_idx) > setup.sample_rows:
        keep = np.sort(rng.choice(len(t_idx), setup.sample_rows, replace=False))
        t_idx, n_idx = t_idx[keep], n_idx[keep]
    daily = t_idx + h - setup.daily_lag_h

    columns: dict[str, np.ndarray] = {
        "target": limited[t_idx + h, n_idx],
        **{f"own_lag_{k}": limited[t_idx - k, n_idx] for k in setup.own_lags_h},
        "own_daily": np.where(daily >= 0, limited[np.maximum(daily, 0), n_idx], np.nan),
        "speed_origin": speed[t_idx, n_idx],
        "speed_target": speed[t_idx + h, n_idx],
        "hour_origin": hour[t_idx],
        "hour_target": hour[t_idx + h],
        "month_index": month_index[t_idx],
        "group": n_idx,
    }
    for name, x in features.items():
        columns[name] = x[t_idx, n_idx]

    logger.info("panel h=%d: %d origins (of %d)", h, len(t_idx), ok.sum())
    return pl.DataFrame(columns)


@dataclass(frozen=True)
class BoostSetup:
    """Classifier and folds shared by every comparison, so feature sets differ only
    in their features. Folds are blocks of whole months (``month_index`` mod
    ``folds``): neighbouring hours, whose limits are almost the same, stay in one
    fold, and each fold mixes seasons and years."""

    folds: int
    max_iter: int
    learning_rate: float
    seed: int


def out_of_fold(
    panel: pl.DataFrame,
    features: Sequence[str],
    categorical: Sequence[str],
    setup: BoostSetup,
) -> np.ndarray:
    """Out-of-fold P(target = 1) from gradient-boosted trees, ``[rows]``."""
    x = panel.select(features).to_numpy().astype(np.float64)
    y = panel["target"].to_numpy().astype(np.int64)
    fold = panel["month_index"].to_numpy() % setup.folds
    is_cat = np.array([f in categorical for f in features])

    out = np.full(len(y), np.nan)
    for k in range(setup.folds):
        held = fold == k
        model = HistGradientBoostingClassifier(
            max_iter=setup.max_iter,
            learning_rate=setup.learning_rate,
            categorical_features=is_cat if is_cat.any() else None,
            early_stopping=False,
            random_state=setup.seed,
        ).fit(x[~held], y[~held])
        out[held] = model.predict_proba(x[held])[:, 1]
    return out


def probability_scores(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """Log loss, Brier score and ROC AUC (NaN if only one class)."""
    both = len(np.unique(y)) == 2
    return {
        "rows": float(len(y)),
        "positive_rate": float(y.mean()) if len(y) else np.nan,
        "log_loss": log_loss(y, p, labels=[0, 1]) if len(y) else np.nan,
        "brier": brier_score_loss(y, p) if len(y) else np.nan,
        "auc": roc_auc_score(y, p) if both else np.nan,
    }


def forecast_gain(
    panel: pl.DataFrame,
    feature_sets: Mapping[str, Sequence[str]],
    categorical: Sequence[str],
    subsets: Mapping[str, pl.Expr],
    setup: BoostSetup,
) -> pl.DataFrame:
    """Out-of-fold scores of each feature set, on every subset of rows.

    The first entry of ``feature_sets`` is the base. ``log_loss_gain`` is the
    relative log-loss reduction against it (positive: the added features help),
    ``brier_gain`` likewise. ``subsets`` maps a name to a row filter on ``panel``
    (e.g. limited at the origin); the subset is chosen after the out-of-fold fit.
    """
    y = panel["target"].to_numpy().astype(np.int64)
    rows = []
    for name, features in feature_sets.items():
        p = out_of_fold(panel, features, categorical, setup)
        for subset, expr in subsets.items():
            # with_columns broadcasts a literal such as pl.lit(True) to every row.
            column = expr.fill_null(False).alias("_subset")
            mask = panel.with_columns(column)["_subset"].to_numpy()
            rows.append(
                {"features": name, "subset": subset}
                | probability_scores(y[mask], p[mask])
            )
        logger.info("fitted feature set %s", name)

    base = next(iter(feature_sets))
    scores = pl.DataFrame(rows)
    reference = scores.filter(pl.col("features") == base).select(
        "subset", pl.col("log_loss").alias("_ll"), pl.col("brier").alias("_br")
    )
    return (
        scores.join(reference, on="subset")
        .with_columns(
            (1 - pl.col("log_loss") / pl.col("_ll")).alias("log_loss_gain"),
            (1 - pl.col("brier") / pl.col("_br")).alias("brier_gain"),
        )
        .drop("_ll", "_br")
    )


def conditional_rates(panel: pl.DataFrame, by: Sequence[str]) -> pl.DataFrame:
    """P(target = 1) and row count per combination of ``by``."""
    return (
        panel.group_by(by)
        .agg(pl.len().alias("rows"), pl.col("target").mean().alias("p_limited_later"))
        .sort(by)
    )


# --- Q2: persistence by reason ----------------------------------------------------


def persistence_by_reason(
    codes: np.ndarray,
    horizons: Sequence[int],
    hour: np.ndarray | None = None,
) -> pl.DataFrame:
    """P(limited at t + h | reason at t) and P(same reason at t + h | reason at t).

    ``codes`` ``[T, N]`` from :func:`reason_code_matrix` (0 = not limited); rows are
    consecutive hours. ``hour`` ``[T]`` (local hour of the origin) adds an
    ``hour`` key. Columns ``horizon_h``, ``reason`` (``none`` for 0), [``hour``],
    ``pairs``, ``p_limited_later``, ``p_same_reason_later``.
    """
    names = {NOT_LIMITED_CODE: "none"} | {c: r for r, c in REASON_CODES.items()}

    def keys_of(by_hour: np.ndarray | None) -> list[str]:
        return ["code", *(["hour"] if by_hour is not None else [])]

    frames = []
    for h in horizons:
        now, later = codes[:-h], codes[h:]
        ok = ~np.isnan(now) & ~np.isnan(later)
        t_idx, _ = np.nonzero(ok)
        columns = {
            "code": now[ok].astype(np.int64),
            "limited_later": later[ok] > 0,
            "same_later": later[ok] == now[ok],
        }
        if hour is not None:
            columns["hour"] = hour[t_idx]
        # Aggregate per horizon so only the small summary is kept in memory.
        frames.append(
            pl.DataFrame(columns)
            .group_by(keys_of(hour))
            .agg(
                pl.len().alias("pairs"),
                pl.col("limited_later").mean().alias("p_limited_later"),
                pl.col("same_later").mean().alias("p_same_reason_later"),
            )
            .with_columns(pl.lit(h).alias("horizon_h"))
        )
        del columns

    keys = ["horizon_h", *keys_of(hour)]
    return (
        pl.concat(frames)
        .with_columns(
            pl.col("code").replace_strict(names, return_dtype=pl.String).alias("reason")
        )
        .sort(keys)
        .select(
            "horizon_h",
            "reason",
            *(["hour"] if hour is not None else []),
            "pairs",
            "p_limited_later",
            "p_same_reason_later",
        )
    )


def runs(x: np.ndarray) -> pl.DataFrame:
    """Runs of consecutive 1.0 in each column of ``[T, N]``; 0 or NaN ends a run.

    Columns ``column``, ``start`` (row), ``hours``. A run cut by the matrix edge
    counts as it is (censored).
    """
    rows = []
    for n in range(x.shape[1]):
        on = np.concatenate([[False], x[:, n] == 1, [False]])
        edges = np.flatnonzero(np.diff(on.astype(np.int8)))
        starts, stops = edges[::2], edges[1::2]
        rows.append(
            pl.DataFrame(
                {"column": np.full(len(starts), n), "start": starts},
                schema={"column": pl.Int64, "start": pl.Int64},
            ).with_columns(pl.Series("hours", stops - starts, dtype=pl.Int64))
        )
    return pl.concat(rows)


def run_cells(x: np.ndarray) -> np.ndarray:
    """``[T, N]``: the length of the run of 1.0 each cell belongs to; NaN elsewhere."""
    out = np.full(x.shape, np.nan)
    for column, start, hours in runs(x).iter_rows():
        out[start : start + hours, column] = hours
    return out


# --- Q3: simultaneous gaps -----------------------------------------------------------


def share_in_crowded_hours(
    null: np.ndarray, thresholds: Sequence[float]
) -> pl.DataFrame:
    """For each threshold f: hours where more than f of the active groups are null,
    and the share of all null group-hours that fall in them.

    ``null`` ``[T, N]``: 1.0 null input, 0.0 value, NaN inactive.
    """
    active, nulls = hourly_counts(null)
    with np.errstate(divide="ignore", invalid="ignore"):
        fraction = np.where(active > 0, nulls / active, 0.0)
    total = nulls.sum()
    return pl.DataFrame(
        {
            "threshold": list(thresholds),
            "hours": [int((fraction > f).sum()) for f in thresholds],
            "share_of_null_group_hours": [
                float(nulls[fraction > f].sum() / total) if total else np.nan
                for f in thresholds
            ],
        }
    )


def shift_within_active(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Each column's values rolled by a random offset among its own present rows.

    Keeps every group's null count, its run lengths (but for the one run cut at the
    wrap) and its active span; breaks only the timing between groups, so it is the
    "independent outages" null model.
    """
    out = np.full_like(x, np.nan)
    for n in range(x.shape[1]):
        rows = np.flatnonzero(~np.isnan(x[:, n]))
        if len(rows):
            out[rows, n] = np.roll(x[rows, n], rng.integers(len(rows)))
    return out


def synchrony_statistics(null: np.ndarray, thresholds: Sequence[float]) -> dict:
    """Summary of how null group-hours bunch in time, for observed or shifted data.

    ``dispersion``: variance / mean of the per-hour null count (≈ 1 or less when
    groups fail independently with similar rates); ``max_nulls``: most groups null
    in one hour; ``share_over_<f>``: share of null group-hours in hours where more
    than f of the active groups are null.
    """
    _, nulls = hourly_counts(null)
    crowded = share_in_crowded_hours(null, thresholds)
    out = {
        "dispersion": float(nulls.var() / nulls.mean()) if nulls.mean() else np.nan,
        "max_nulls": float(nulls.max()),
    }
    for f, share in crowded.select("threshold", "share_of_null_group_hours").rows():
        out[f"share_over_{f:g}"] = share
    return out


def synchrony_test(
    null: np.ndarray, thresholds: Sequence[float], draws: int, seed: int
) -> pl.DataFrame:
    """Observed :func:`synchrony_statistics` against ``draws`` shifted copies.

    Columns ``statistic``, ``observed``, ``shifted_mean``, ``shifted_low``,
    ``shifted_high`` (2.5% and 97.5% of the draws).
    """
    rng = np.random.default_rng(seed)
    observed = synchrony_statistics(null, thresholds)
    shifted = [
        synchrony_statistics(shift_within_active(null, rng), thresholds)
        for _ in range(draws)
    ]
    rows = []
    for name, value in observed.items():
        values = np.array([s[name] for s in shifted])
        rows.append(
            {
                "statistic": name,
                "observed": value,
                "shifted_mean": float(values.mean()),
                "shifted_low": float(np.quantile(values, 0.025)),
                "shifted_high": float(np.quantile(values, 0.975)),
            }
        )
    return pl.DataFrame(rows)


def neighbour_coverage(null: np.ndarray, adjacency_matrix: np.ndarray) -> dict:
    """Null group-hours by what their neighbours (``adjacency_matrix``) hold.

    ``null`` ``[T, N]`` (1.0 / 0.0 / NaN inactive). Classes: ``no_neighbour``
    (the group has none within the radius), ``none_active`` (neighbours exist but
    none is active), ``all_null`` (every active neighbour null too),
    ``some_value`` (at least one neighbour has a value: the graph could fill it).
    """
    a = adjacency_matrix.astype(np.float64).T
    has_value = (null == 0).astype(np.float64) @ a
    active = (~np.isnan(null)).astype(np.float64) @ a
    is_null = null == 1
    lonely = adjacency_matrix.sum(axis=1) == 0

    no_neighbour = is_null & lonely[None, :]
    none_active = is_null & ~lonely[None, :] & (active == 0)
    some_value = is_null & (has_value > 0)
    all_null = is_null & ~no_neighbour & ~none_active & ~some_value
    return {
        "null_group_hours": int(is_null.sum()),
        "no_neighbour": int(no_neighbour.sum()),
        "none_active": int(none_active.sum()),
        "all_null": int(all_null.sum()),
        "some_value": int(some_value.sum()),
    }
