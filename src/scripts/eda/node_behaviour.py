"""How single nodes behave against their own power curve (``10_node_behaviour``).

Four questions about each stable group (D-007), train only (D-031):

1. **Commissioning ramp-up.** Does the capacity factor sag for weeks after the
   group's installed capacity steps up?
2. **Level shifts.** Is the group's power curve the same in its first and last train
   year, across its capacity steps?
3. **Partial outages.** Long stretches well below the group's own power curve
   that D-032's rules (zeros, stuck values, capacity) do not catch.
4. **Night against day.** Does the ERA5-to-output relation change with the hour?

Everything is measured against a **power curve**: per group, the mean training target
(``target_capacity_factor_train``, available power, so curtailment does not lower it)
in 0.5 m/s bins of ERA5 100 m speed. The **ratio** of a window is
Σ target / Σ curve(speed) over its hours: the share of the output the curve expects
that the group delivered. ERA5's errors are shared by neighbours (the same weather
system is misplaced for all of them), so ratios are divided by a **regional
control**: the same ratio summed over the region's other groups that are not near a
capacity step (leave-one-out).

Matrices are ``[T, N]`` (train hours × groups), NaN where a value is masked or the
group inactive. Day arrays are ``[D, N]`` over local (Brasília) days. Times follow
D-038: UTC labels at the end of each hour; local hours and days use the interval
start.
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import polars as pl

from scripts.eda import silver as se
from scripts.eda import spatial_decay as sd
from scripts.silver.build import LayerReader
from scripts.silver.nodes import GROUP, NODE
from scripts.silver.time import HOUR, ONS_TIME_ZONE, TIME
from scripts.utils.paths import DataPaths

logger = logging.getLogger(__name__)

HOURS_PER_DAY = 24
DAYS_PER_WEEK = 7
MAIN_TARGET = "target_capacity_factor"

# --- power curve ------------------------------------------------------------------

# As in 08 §12: fine enough to follow the curve's steep part (3–12 m/s).
SPEED_BIN_MS = 0.5
# Above ~15 m/s turbines sit at rated power or cut out, and hours are few; pooling
# them into one top bin keeps that bin's mean stable.
CURVE_TOP_MS = 16.0
# A bin's mean over fewer hours is too noisy to define the curve; such bins are
# filled by interpolation between their neighbours.
MIN_BIN_HOURS = 20

# --- capacity steps -----------------------------------------------------------------

# Reorganizations move a plant's capacity from one ONS node to another, sometimes
# hours apart (a −X then +X at group level). Changes closer than this are one event,
# with their net size.
STEP_MERGE_HOURS = 72
# Net changes below this are rounding or re-registrations, not new turbines.
MIN_STEP_MW = 1.0


@dataclass(frozen=True)
class TrainData:
    """Train matrices for the node-behaviour questions.

    ``times``: ``[T]`` hour labels (UTC, end of hour, every train hour).
    ``nodes``: one row per column (``stable_group``, ``region``, ``state``, ...).
    ``target``, ``main``: training and main-score targets (capacity factor);
    ``limited``: ``limited_share`` (0–1); ``speed``: ERA5 100 m speed (m/s);
    ``capacity``: installed capacity summed over the group's ONS nodes (MW, 0 where
    none). All ``[T, N]``. ``hour`` and ``day``: ``[T]`` local hour of day (0–23) and
    local day index (0…D−1), interval start.
    """

    times: pl.Series
    nodes: pl.DataFrame
    target: np.ndarray
    main: np.ndarray
    limited: np.ndarray
    speed: np.ndarray
    capacity: np.ndarray
    hour: np.ndarray
    day: np.ndarray

    @property
    def n_days(self) -> int:
        return int(self.day.max()) + 1


def local_days(times: pl.Series) -> np.ndarray:
    """Local (Brasília) day index ``[T]`` of end-labelled UTC hours, from 0."""
    dates = (times - HOUR).dt.convert_time_zone(ONS_TIME_ZONE).dt.date()
    first = dates.min()
    return ((dates - first).dt.total_days()).to_numpy().astype(np.int64)


def capacity_matrix(
    paths: DataPaths, groups: Sequence[str], times: pl.Series
) -> np.ndarray:
    """Installed capacity per group and hour, ``[T, N]`` MW (0 where none).

    Summed over the group's ONS nodes from ``ons_node_hour.capacity_mw`` (last
    published value carried forward, D-038), part by part (a batch of ONS nodes) so
    no (group, time) aggregation of the whole table is needed (D-031).
    """
    reader = LayerReader(paths)
    members = reader.silver("node_members", [NODE, GROUP]).collect()
    column = {g: j for j, g in enumerate(groups)}
    first, last = times[0], times[-1]
    out = np.zeros((len(times), len(groups)))

    for part in se.metadata(paths, "ons_node_hour")["parts"]:
        frame = (
            pl.scan_parquet(paths.silver / "ons_node_hour" / part["part"])
            .select(NODE, TIME, "capacity_mw")
            .filter(
                pl.col(TIME).is_between(first, last)
                & pl.col("capacity_mw").is_not_null()
            )
            .join(members.lazy(), on=NODE, how="inner")
            .filter(pl.col(GROUP).is_in(list(groups)))
            .collect()
        )
        rows = ((frame[TIME] - first).dt.total_hours()).to_numpy()
        cols = frame[GROUP].replace_strict(column).to_numpy()
        np.add.at(out, (rows, cols), frame["capacity_mw"].to_numpy())

    return out


def load_train(paths: DataPaths) -> TrainData:
    """Every train matrix for groups with a position and a train target value."""
    nodes = pl.concat(
        [
            sd.northeast_nodes(paths, region).with_columns(region=pl.lit(region))
            for region in ("Nordeste", "Sul")
        ]
    )
    groups = nodes[GROUP].to_list()
    end = se.train_end()

    times, matrices = sd.train_matrices(paths, groups, end)
    extra = (
        LayerReader(paths)
        .silver("node_hour", [GROUP, TIME, MAIN_TARGET, "limited_share"])
        .filter((pl.col(TIME) <= end) & pl.col(GROUP).is_in(groups))
        .collect(engine="streaming")
    )
    matrices["main"] = sd.hour_matrix(extra, MAIN_TARGET, groups, times)
    matrices["limited"] = sd.hour_matrix(extra, "limited_share", groups, times)
    del extra
    matrices["capacity"] = capacity_matrix(paths, groups, times)

    nodes, matrices = sd.drop_inactive(nodes, matrices, key="cf")
    _, hour = sd.local_calendar(times)
    data = TrainData(
        times=times,
        nodes=nodes,
        target=matrices["cf"],
        main=matrices["main"],
        limited=matrices["limited"],
        speed=matrices["speed"],
        capacity=matrices["capacity"],
        hour=hour,
        day=local_days(times),
    )
    logger.info(
        "train data: %d hours, %d local days, %d groups",
        len(times),
        data.n_days,
        len(nodes),
    )
    return data


def day_last(x: np.ndarray, day: np.ndarray) -> np.ndarray:
    """``x`` ``[T, ...]`` at each day's last hour: ``[D, ...]``."""
    last = np.r_[np.nonzero(np.diff(day))[0], len(day) - 1]
    return x[last]


# --- capacity steps ---------------------------------------------------------------


def capacity_steps(
    capacity: np.ndarray,
    merge_hours: int = STEP_MERGE_HOURS,
    min_mw: float = MIN_STEP_MW,
) -> pl.DataFrame:
    """Net capacity changes per group, ``capacity`` ``[T, N]`` MW.

    Hourly changes closer than ``merge_hours`` to the previous one form one event.
    Columns: ``column`` (group index), ``start`` and ``end`` (hour index of the
    event's first and last change), ``before_mw`` and ``after_mw`` (capacity just
    before ``start`` and at ``end``), ``delta_mw``, ``share`` (``delta_mw`` /
    ``after_mw``: the share of the new capacity that is new, MW/MW) and ``kind``:
    ``start`` (from 0), ``increase`` or ``decrease``. Events with
    ``|delta_mw| < min_mw`` are dropped.
    """
    diff = np.diff(capacity, axis=0)
    events = []
    for j in range(capacity.shape[1]):
        changes = np.nonzero(np.abs(diff[:, j]) > 0)[0] + 1
        if changes.size == 0:
            continue
        new_event = np.diff(changes, prepend=-(merge_hours + 1)) > merge_hours
        for block in np.split(changes, np.nonzero(new_event)[0][1:]):
            start, end = int(block[0]), int(block[-1])
            before, after = capacity[start - 1, j], capacity[end, j]
            events.append((j, start, end, before, after))

    frame = pl.DataFrame(
        events,
        schema={
            "column": pl.Int64,
            "start": pl.Int64,
            "end": pl.Int64,
            "before_mw": pl.Float64,
            "after_mw": pl.Float64,
        },
        orient="row",
    ).with_columns((pl.col("after_mw") - pl.col("before_mw")).alias("delta_mw"))

    return (
        frame.filter(pl.col("delta_mw").abs() >= min_mw)
        .with_columns(
            pl.when(pl.col("after_mw") > 0)
            .then(pl.col("delta_mw") / pl.col("after_mw"))
            .alias("share"),
            pl.when(pl.col("before_mw") <= 0)
            .then(pl.lit("start"))
            .when(pl.col("delta_mw") > 0)
            .then(pl.lit("increase"))
            .otherwise(pl.lit("decrease"))
            .alias("kind"),
        )
        .sort("column", "start")
    )


def near_steps(
    steps: pl.DataFrame, shape: tuple[int, int], before: int, after: int
) -> np.ndarray:
    """``[T, N]`` True within ``[start − before, end + after)`` hours of a step."""
    out = np.zeros(shape, dtype=bool)
    for j, start, end in steps.select("column", "start", "end").iter_rows():
        out[max(start - before, 0) : min(end + after, shape[0]), j] = True
    return out


def plant_join_lags(
    steps: pl.DataFrame,
    plants: pl.DataFrame,
    nodes: pl.DataFrame,
    times: pl.Series,
) -> pl.DataFrame:
    """Each step with the nearest plant ``first_time`` of its group, in days.

    ``plants``: ``stable_group``, ``first_time`` (its first half-hour in the plant
    detail, D-038). ``lag_days`` = plant first time − step start (days; negative:
    the plant was published before the capacity was). Plants present from the
    detail's first day are not joins and are left out by the caller.
    """
    step_times = steps.with_columns(
        pl.Series("step_time", times.gather(steps["start"].to_list())),
        pl.col("column")
        .replace_strict(dict(enumerate(nodes[GROUP])), return_dtype=pl.String)
        .alias(GROUP),
    )
    joined = step_times.join(plants.select(GROUP, "first_time"), on=GROUP, how="left")
    lag = (pl.col("first_time") - pl.col("step_time")).dt.total_hours() / HOURS_PER_DAY

    return (
        joined.with_columns(lag.alias("lag_days"))
        .sort(lag.abs(), nulls_last=True)
        .group_by("column", "start", maintain_order=True)
        .first()
        .sort("column", "start")
    )


# --- power curve ------------------------------------------------------------------


def speed_bins(
    speed: np.ndarray, bin_ms: float = SPEED_BIN_MS, top_ms: float = CURVE_TOP_MS
) -> tuple[np.ndarray, int]:
    """Bin index of each speed (int, −1 where NaN) and the number of bins.

    Speeds at or above ``top_ms`` go to the last bin.
    """
    n_bins = int(np.ceil(top_ms / bin_ms))
    out = np.full(speed.shape, -1, dtype=np.int64)
    valid = ~np.isnan(speed)
    out[valid] = np.minimum((speed[valid] / bin_ms).astype(np.int64), n_bins - 1)
    return out, n_bins


def binned_curve(
    values: np.ndarray, bins: np.ndarray, n_bins: int, min_hours: int = MIN_BIN_HOURS
) -> np.ndarray:
    """Mean of ``values`` ``[t]`` per bin, ``[n_bins]``.

    Bins with fewer than ``min_hours`` are interpolated linearly between the nearest
    well-filled bins (held flat beyond the ends); all NaN if no bin is well filled.
    ``values`` and ``bins`` are 1-D and already restricted to the fitting hours.
    """
    ok = (bins >= 0) & ~np.isnan(values)
    counts = np.bincount(bins[ok], minlength=n_bins)
    sums = np.bincount(bins[ok], weights=values[ok], minlength=n_bins)
    filled = counts >= min_hours
    if not filled.any():
        return np.full(n_bins, np.nan)

    centres = np.arange(n_bins)
    return np.interp(centres, centres[filled], sums[filled] / counts[filled])


def group_curves(
    target: np.ndarray,
    bins: np.ndarray,
    n_bins: int,
    fit_mask: np.ndarray,
    min_hours: int = MIN_BIN_HOURS,
) -> np.ndarray:
    """One curve per group, ``[n_bins, N]``, fitted on the hours of ``fit_mask``."""
    curves = np.full((n_bins, target.shape[1]), np.nan)
    for j in range(target.shape[1]):
        rows = fit_mask[:, j]
        curves[:, j] = binned_curve(target[rows, j], bins[rows, j], n_bins, min_hours)
    return curves


def curve_values(curves: np.ndarray, bins: np.ndarray) -> np.ndarray:
    """Each hour's curve value ``[T, N]`` (capacity factor), NaN where no speed."""
    cols = np.broadcast_to(np.arange(bins.shape[1]), bins.shape)
    out = curves[np.clip(bins, 0, None), cols]
    out[bins < 0] = np.nan
    return out


# --- ratios against the curve -----------------------------------------------------


@dataclass(frozen=True)
class PeriodSums:
    """Sums per period (day or week) and group, each ``[P, N]``.

    ``target`` and ``expected``: Σ target and Σ curve over the group's hours with
    both (capacity factor × h); ``control_target`` and ``control_expected``: the
    regional control's sums over the same hours; ``hours``: those hours.
    """

    target: np.ndarray
    expected: np.ndarray
    control_target: np.ndarray
    control_expected: np.ndarray
    hours: np.ndarray

    def window(self, j: int, first: int, stop: int) -> tuple[float, float, int]:
        """Raw ratio, control ratio and hours over periods ``[first, stop)``."""
        first, stop = max(first, 0), min(stop, self.hours.shape[0])
        if stop <= first:
            return np.nan, np.nan, 0
        s = slice(first, stop)
        expected, control = self.expected[s, j].sum(), self.control_expected[s, j].sum()
        raw = self.target[s, j].sum() / expected if expected > 0 else np.nan
        ctrl = self.control_target[s, j].sum() / control if control > 0 else np.nan
        return raw, ctrl, int(self.hours[s, j].sum())

    def raw(self) -> np.ndarray:
        """Per-period ratio without the control, ``[P, N]`` (NaN if undefined)."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(self.expected > 0, self.target / self.expected, np.nan)

    def adjusted(self) -> np.ndarray:
        """Per-period ratio divided by the control's, ``[P, N]`` (NaN if undefined)."""
        with np.errstate(divide="ignore", invalid="ignore"):
            raw = self.target / self.expected
            ctrl = self.control_target / self.control_expected
            return np.where(
                (self.expected > 0) & (self.control_expected > 0), raw / ctrl, np.nan
            )


def period_sums(
    target: np.ndarray,
    expected: np.ndarray,
    exclude: np.ndarray,
    regions: np.ndarray,
    period: np.ndarray,
    n_periods: int,
) -> PeriodSums:
    """:class:`PeriodSums` of ``target`` against ``expected`` (both ``[T, N]``).

    ``exclude`` ``[T, N]``: hours a group may not serve as control (near its own
    capacity step). ``regions`` ``[N]``: region code per group. ``period`` ``[T]``:
    period index of each hour. The control of group j at hour t sums the region's
    other groups that have both values and are not excluded (leave-one-out).
    """
    valid = ~np.isnan(target) & ~np.isnan(expected)
    tgt = np.where(valid, target, 0.0)
    exp = np.where(valid, expected, 0.0)
    usable = valid & ~exclude

    control_t = np.zeros_like(tgt)
    control_e = np.zeros_like(exp)
    for r in np.unique(regions):
        cols = regions == r
        own_t = np.where(usable[:, cols], tgt[:, cols], 0.0)
        own_e = np.where(usable[:, cols], exp[:, cols], 0.0)
        total_t, total_e = own_t.sum(axis=1), own_e.sum(axis=1)
        control_t[:, cols] = np.where(valid[:, cols], total_t[:, None] - own_t, 0.0)
        control_e[:, cols] = np.where(valid[:, cols], total_e[:, None] - own_e, 0.0)

    def by_period(x: np.ndarray) -> np.ndarray:
        out = np.zeros((n_periods, x.shape[1]))
        np.add.at(out, period, x)
        return out

    return PeriodSums(
        target=by_period(tgt),
        expected=by_period(exp),
        control_target=by_period(control_t),
        control_expected=by_period(control_e),
        hours=by_period(valid.astype(np.float64)),
    )


def usable_days(sums: PeriodSums, min_hours: int, min_expected_cf: float) -> np.ndarray:
    """``[D, N]`` True where a day's ratio is defined well enough to use.

    At least ``min_hours`` hours with both values, and a mean expected capacity
    factor of at least ``min_expected_cf``: on calm days the curve expects almost
    nothing, and a ratio of two small numbers is noise.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_expected = sums.expected / sums.hours
    return (
        (sums.hours >= min_hours)
        & (mean_expected >= min_expected_cf)
        & (sums.control_expected > 0)
    )


# --- Q1: event study ----------------------------------------------------------------


def event_design(
    steps: pl.DataFrame,
    day_capacity: np.ndarray,
    step_days: np.ndarray,
    pre_weeks: int,
    post_weeks: int,
) -> np.ndarray:
    """Event-time regressors ``[D, N, K]``, K = ``pre_weeks + post_weeks + 1``.

    For group j on day d, regressor k sums ΔC_s / C_j(d) over j's steps s that lie
    k weeks before d (k = −pre…post−1, columns 0…K−2), and the last column sums
    those ``post_weeks`` or more weeks old. If a step's new capacity produces a
    fraction f of what the old capacity does, the group's ratio is
    1 − (1 − f)·ΔC/C, so a coefficient estimates f − 1: minus the share of the new
    capacity that is missing that week. ``day_capacity`` ``[D, N]`` (MW, the day's
    last hour); ``step_days`` ``[S]`` local day of each step's start.
    """
    n_days, n_groups = day_capacity.shape
    n_k = pre_weeks + post_weeks + 1
    out = np.zeros((n_days, n_groups, n_k))
    days = np.arange(n_days)

    for (j, delta), d0 in zip(
        steps.select("column", "delta_mw").iter_rows(), step_days, strict=True
    ):
        week = np.floor_divide(days - d0, DAYS_PER_WEEK)
        k = np.where(week >= post_weeks, n_k - 1, week + pre_weeks)
        inside = week >= -pre_weeks
        with np.errstate(divide="ignore", invalid="ignore"):
            weight = np.where(day_capacity[:, j] > 0, delta / day_capacity[:, j], 0.0)
        out[days[inside], j, k[inside]] += weight[inside]

    return out


@dataclass(frozen=True)
class EventStudy:
    """Coefficients ``[K]`` with bootstrap quantiles ``[K]`` (group resampling)."""

    coef: np.ndarray
    low: np.ndarray
    high: np.ndarray
    observations: int
    groups: int


def event_study(
    y: np.ndarray,
    weight: np.ndarray,
    design: np.ndarray,
    columns: Sequence[int],
    n_boot: int,
    seed: int,
    interval: float,
) -> EventStudy:
    """Weighted least squares of ``y`` on ``design`` with a fixed effect per group.

    ``y``, ``weight`` ``[D, N]`` (NaN / 0 where unused), ``design`` ``[D, N, K]``.
    Only ``columns`` (groups) enter. The fixed effect absorbs each group's own level
    against its curve. Confidence bounds: ``interval`` quantile range of a bootstrap
    that resamples groups (days of a group are not independent).
    """
    blocks_a, blocks_b, observations = [], [], 0
    for j in columns:
        rows = ~np.isnan(y[:, j]) & (weight[:, j] > 0)
        if rows.sum() < 2:
            continue
        w = weight[rows, j]
        x = design[rows, j, :]
        yj = y[rows, j]
        x = x - (w[:, None] * x).sum(axis=0) / w.sum()
        yj = yj - (w * yj).sum() / w.sum()
        blocks_a.append(x.T @ (w[:, None] * x))
        blocks_b.append(x.T @ (w * yj))
        observations += int(rows.sum())

    a, b = np.stack(blocks_a), np.stack(blocks_b)
    coef = np.linalg.lstsq(a.sum(axis=0), b.sum(axis=0), rcond=None)[0]

    rng = np.random.default_rng(seed)
    draws = np.empty((n_boot, coef.size))
    for i in range(n_boot):
        pick = rng.integers(0, len(a), len(a))
        draws[i] = np.linalg.lstsq(
            a[pick].sum(axis=0), b[pick].sum(axis=0), rcond=None
        )[0]
    tail = (1 - interval) / 2

    return EventStudy(
        coef=coef,
        low=np.quantile(draws, tail, axis=0),
        high=np.quantile(draws, 1 - tail, axis=0),
        observations=observations,
        groups=len(a),
    )


# --- Q1: step by step -------------------------------------------------------------


def window_outcomes(
    sums: PeriodSums,
    anchors: Sequence[tuple[int, int]],
    before_days: int,
    after_weeks: int,
    min_hours: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Control-adjusted ratio before each anchor and in each week after it.

    ``anchors``: (group column, local day). Returns ``before`` ``[A]`` (ratio over
    ``[day − before_days, day)``) and ``weekly`` ``[A, after_weeks]`` (week k covers
    ``[day + 7k, day + 7k + 7)``). NaN where a window has under ``min_hours``.
    """
    before = np.full(len(anchors), np.nan)
    weekly = np.full((len(anchors), after_weeks), np.nan)

    def adjusted(j: int, first: int, stop: int) -> float:
        raw, ctrl, hours = sums.window(j, first, stop)
        return raw / ctrl if hours >= min_hours and ctrl > 0 else np.nan

    for a, (j, d0) in enumerate(anchors):
        before[a] = adjusted(j, d0 - before_days, d0)
        for k in range(after_weeks):
            start = d0 + k * DAYS_PER_WEEK
            weekly[a, k] = adjusted(j, start, start + DAYS_PER_WEEK)

    return before, weekly


def sag_summary(
    before: np.ndarray,
    weekly: np.ndarray,
    share: np.ndarray,
    sag_weeks: int,
    recovered_fraction: float,
) -> pl.DataFrame:
    """Per step: the sag over its first ``sag_weeks`` weeks and how long it lasts.

    ``deficit`` = before − mean of weeks 0…sag_weeks−1 (ratio units: share of the
    curve's output); ``missing`` = deficit / ``share`` (share of the new capacity
    that seems not to produce); ``weeks_to_recover`` = first week whose deficit is
    below ``recovered_fraction`` × share (null if none within the weeks given).
    """
    deficit_weekly = before[:, None] - weekly
    with warnings.catch_warnings():
        # A step whose early weeks all lack hours has no mean: NaN, then null.
        warnings.simplefilter("ignore", RuntimeWarning)
        early = np.nanmean(weekly[:, :sag_weeks], axis=1)
    deficit = before - early
    recovered = deficit_weekly < recovered_fraction * share[:, None]
    first = np.where(recovered.any(axis=1), recovered.argmax(axis=1), -1)

    return pl.DataFrame(
        {
            "before": before,
            "early": early,
            "deficit": deficit,
            "missing": deficit / share,
            "deepest_week_deficit": np.nanmax(
                np.where(np.isnan(deficit_weekly), -np.inf, deficit_weekly), axis=1
            ),
            "weeks_to_recover": first,
        },
        nan_to_null=True,
    ).with_columns(
        pl.when(pl.col("weeks_to_recover") >= 0)
        .then(pl.col("weeks_to_recover"))
        .alias("weeks_to_recover")
    )


def placebo_anchors(
    usable: np.ndarray,
    exclude_days: np.ndarray,
    columns: Sequence[int],
    draws: int,
    seed: int,
) -> list[tuple[int, int]]:
    """Random (group, day) anchors away from real steps: the no-step reference.

    ``usable`` ``[D, N]``: days with a ratio; ``exclude_days`` ``[D, N]``: days whose
    windows would touch a real step. Sampled uniformly over the allowed (day, group)
    cells of ``columns``.
    """
    allowed = usable & ~exclude_days
    cells = [(j, d) for j in columns for d in np.nonzero(allowed[:, j])[0]]
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(cells), size=min(draws, len(cells)), replace=False)
    return [(int(cells[i][0]), int(cells[i][1])) for i in pick]


def exclusion_days(
    steps: pl.DataFrame,
    step_days: np.ndarray,
    shape: tuple[int, int],
    before: int,
    after: int,
) -> np.ndarray:
    """``[D, N]`` True on days within ``[day − before, day + after)`` of a step."""
    out = np.zeros(shape, dtype=bool)
    for j, d0 in zip(steps["column"], step_days, strict=True):
        out[max(d0 - before, 0) : min(d0 + after, shape[0]), j] = True
    return out


# --- Q2: level shifts ---------------------------------------------------------------


@dataclass(frozen=True)
class ShiftSums:
    """Σ target and Σ before-curve over the after window: overall and per band."""

    target: np.ndarray  # [1 + bands]
    expected: np.ndarray  # [1 + bands]
    hours: int


def shift_sums(
    target: np.ndarray,
    bins: np.ndarray,
    n_bins: int,
    before_rows: np.ndarray,
    after_rows: np.ndarray,
    band_of_bin: np.ndarray,
    n_bands: int,
    min_hours: int,
    min_bin_hours: int = MIN_BIN_HOURS,
) -> ShiftSums | None:
    """Fit a curve on ``before_rows`` and sum it against the target on ``after_rows``.

    ``target``, ``bins``: one group's ``[T]`` series. ``band_of_bin`` ``[n_bins]``
    maps each speed bin to a band (−1: in no band). Returns None if either window
    has fewer than ``min_hours`` hours with a target and a speed.
    """
    ok = ~np.isnan(target) & (bins >= 0)
    before, after = before_rows & ok, after_rows & ok
    if before.sum() < min_hours or after.sum() < min_hours:
        return None

    curve = binned_curve(target[before], bins[before], n_bins, min_bin_hours)
    expected = curve[bins[after]]
    observed = target[after]
    band = band_of_bin[bins[after]]
    tgt = np.zeros(1 + n_bands)
    exp = np.zeros(1 + n_bands)
    tgt[0], exp[0] = observed.sum(), expected.sum()
    for b in range(n_bands):
        rows = band == b
        tgt[1 + b], exp[1 + b] = observed[rows].sum(), expected[rows].sum()

    return ShiftSums(target=tgt, expected=exp, hours=int(after.sum()))


def level_shift(
    target: np.ndarray,
    bins: np.ndarray,
    n_bins: int,
    regions: np.ndarray,
    busy: np.ndarray,
    column: int,
    before: tuple[int, int],
    after: tuple[int, int],
    band_of_bin: np.ndarray,
    n_bands: int,
    min_hours: int,
) -> np.ndarray | None:
    """Control-adjusted shift of one group's output against its own earlier curve.

    ``before`` and ``after``: hour ranges ``[start, stop)``. The group's ratio
    (Σ target / Σ before-curve over the after window) is divided by the same ratio
    pooled over the region's other groups with no step anywhere in
    ``[before start, after stop)`` (``busy`` ``[T, N]`` marks hours near a step),
    so a season that ERA5 handles differently does not pass for a shift. Returns
    ``[1 + n_bands]`` shifts (adjusted ratio − 1; overall then per band), or None.
    """
    rows = np.arange(target.shape[0])
    before_rows = (rows >= before[0]) & (rows < before[1])
    after_rows = (rows >= after[0]) & (rows < after[1])
    span = slice(before[0], after[1])
    args = (n_bins, before_rows, after_rows, band_of_bin, n_bands, min_hours)

    own = shift_sums(target[:, column], bins[:, column], *args)
    if own is None:
        return None
    control_t = np.zeros(1 + n_bands)
    control_e = np.zeros(1 + n_bands)
    for j in np.nonzero(regions == regions[column])[0]:
        if j == column or busy[span, j].any():
            continue
        other = shift_sums(target[:, j], bins[:, j], *args)
        if other is not None:
            control_t += other.target
            control_e += other.expected

    with np.errstate(divide="ignore", invalid="ignore"):
        own_ratio = own.target / own.expected
        control_ratio = control_t / control_e
    return own_ratio / control_ratio - 1


# --- Q3: runs of low output --------------------------------------------------------


def low_runs(
    state: np.ndarray, min_low_days: int, max_bridge: int
) -> list[tuple[int, int, int]]:
    """Runs of low days in one group's ``[D]`` day states.

    ``state``: 1 low, 0 not low, −1 unknown (no usable ratio). A run is a stretch of
    low days broken by a not-low day or by more than ``max_bridge`` consecutive
    unknown days; unknown days inside it neither count nor break it. Returns
    (first day, last day, low days) for runs with at least ``min_low_days`` low days.
    """
    runs = []
    first = last = -1
    low = unknown = 0
    for d, s in enumerate(state):
        if s == 1:
            if first < 0:
                first = d
            last, low, unknown = d, low + 1, 0
        elif s == -1 and first >= 0 and unknown < max_bridge:
            unknown += 1
        else:
            if low >= min_low_days:
                runs.append((first, last, low))
            first = last = -1
            low = unknown = 0
    if low >= min_low_days:
        runs.append((first, last, low))
    return runs


def day_states(
    adjusted: np.ndarray, usable: np.ndarray, threshold: float
) -> np.ndarray:
    """``[D, N]`` day states: 1 below ``threshold``, 0 at or above, −1 unusable."""
    state = np.where(adjusted < threshold, 1, 0)
    return np.where(usable, state, -1)


def all_runs(state: np.ndarray, min_low_days: int, max_bridge: int) -> pl.DataFrame:
    """:func:`low_runs` of every group: ``column``, ``first_day``, ``last_day``,
    ``low_days``, ``span_days``."""
    rows = [
        (j, first, last, low)
        for j in range(state.shape[1])
        for first, last, low in low_runs(state[:, j], min_low_days, max_bridge)
    ]
    return pl.DataFrame(
        rows,
        schema={
            "column": pl.Int64,
            "first_day": pl.Int64,
            "last_day": pl.Int64,
            "low_days": pl.Int64,
        },
        orient="row",
    ).with_columns((pl.col("last_day") - pl.col("first_day") + 1).alias("span_days"))


# --- Q4: hour of day ----------------------------------------------------------------


def residual_by_hour(
    target: np.ndarray, expected: np.ndarray, hour: np.ndarray
) -> dict[str, np.ndarray]:
    """Per local hour and group: mean residual, R² and hours, each ``[24, N]``.

    Residual = target − curve (capacity factor). R² = 1 − Σ residual² / Σ (target −
    its mean at that hour)²: how much of the variance at that hour the curve
    explains (NaN with fewer than 2 hours).
    """
    n = target.shape[1]
    bias = np.full((HOURS_PER_DAY, n), np.nan)
    r2 = np.full((HOURS_PER_DAY, n), np.nan)
    hours = np.zeros((HOURS_PER_DAY, n))
    valid = ~np.isnan(target) & ~np.isnan(expected)
    for h in range(HOURS_PER_DAY):
        rows = hour == h
        v = valid[rows]
        t = np.where(v, target[rows], np.nan)
        e = np.where(v, expected[rows], np.nan)
        count = v.sum(axis=0)
        hours[h] = count
        with np.errstate(divide="ignore", invalid="ignore"):
            resid = t - e
            bias[h] = np.nansum(resid, axis=0) / count
            mean = np.nansum(t, axis=0) / count
            sst = np.nansum((t - mean) ** 2, axis=0)
            r2[h] = np.where(count >= 2, 1 - np.nansum(resid**2, axis=0) / sst, np.nan)

    return {"bias": bias, "r2": r2, "hours": hours}


def wind_sums_by_hour(paths: DataPaths, end: datetime) -> pl.DataFrame:
    """Per ONS node, group and local hour: sums for r and bias, ERA5 vs measured.

    ``ons_node_hour.wind_ms`` (hourly mean of valid measured wind, nacelle height,
    m/s) against ERA5 100 m speed at the group's centre, train hours up to ``end``.
    x = measured, y = ERA5 (the sums :func:`scripts.eda.silver.pair_stats` reads).
    Part by part (a batch of ONS nodes), so each join holds ~20 nodes.
    """
    reader = LayerReader(paths)
    members = reader.silver("node_members", [NODE, GROUP]).collect()
    speed = se.era5_speed()
    x, y = pl.col("wind_ms"), pl.col("era5_ms")

    out = []
    for part in se.metadata(paths, "ons_node_hour")["parts"]:
        measured = (
            pl.scan_parquet(paths.silver / "ons_node_hour" / part["part"])
            .select(NODE, TIME, "wind_ms")
            .filter((pl.col(TIME) <= end) & x.is_not_null())
            .join(members.lazy(), on=NODE, how="inner")
            .collect()
        )
        era5 = (
            reader.silver("node_weather_hour", [GROUP, TIME, "u100", "v100"])
            .filter(
                (pl.col(TIME) <= end)
                & pl.col(GROUP).is_in(measured[GROUP].unique().implode())
            )
            .select(GROUP, TIME, speed.alias("era5_ms"))
            .collect(engine="streaming")
        )
        local_hour = (pl.col(TIME) - HOUR).dt.convert_time_zone(ONS_TIME_ZONE).dt.hour()
        out.append(
            measured.join(era5, on=[GROUP, TIME], how="inner")
            .filter(y.is_not_null())
            .with_columns(local_hour.alias("hour"))
            .group_by(NODE, GROUP, "hour")
            .agg(
                pl.len().alias("n"),
                x.sum().alias("sx"),
                y.sum().alias("sy"),
                (x * x).sum().alias("sxx"),
                (y * y).sum().alias("syy"),
                (x * y).sum().alias("sxy"),
            )
        )
        logger.debug("wind sums by hour: %s", part["part"])

    return pl.concat(out).sort(NODE, "hour")


# --- notebook helpers --------------------------------------------------------------


def local_months(times: pl.Series) -> tuple[np.ndarray, list[str]]:
    """Local month index ``[T]`` (from 0) of end-labelled hours, and month labels."""
    months = (times - HOUR).dt.convert_time_zone(ONS_TIME_ZONE).dt.strftime("%Y-%m")
    labels = sorted(months.unique().to_list())
    index = months.replace_strict({m: i for i, m in enumerate(labels)}).to_numpy()
    return index.astype(np.int64), labels


def fitted_curve(
    target: np.ndarray,
    speed: np.ndarray,
    away: np.ndarray,
    bin_ms: float = SPEED_BIN_MS,
    top_ms: float = CURVE_TOP_MS,
    min_hours: int = MIN_BIN_HOURS,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Each group's curve fitted on the hours of ``away`` and its value at every hour.

    Returns ``fit`` ``[T, N]`` (capacity factor), ``bins`` ``[T, N]`` and the number
    of bins.
    """
    bins, n_bins = speed_bins(speed, bin_ms, top_ms)
    curves = group_curves(target, bins, n_bins, away & ~np.isnan(target), min_hours)
    return curve_values(curves, bins), bins, n_bins


def run_details(
    runs: pl.DataFrame,
    data: TrainData,
    adjusted: np.ndarray,
    after_step_days: np.ndarray,
) -> pl.DataFrame:
    """Each low run with what else happens inside it.

    ``adjusted`` ``[D, N]``: day ratios used to find the runs. ``after_step_days``
    ``[D, N]``: days soon after a capacity step (Q1's ramp-up window). Adds the
    group, first and last local date, ``hours`` with a training target,
    ``target_null_share`` (hours of the span without one: masked or members
    missing), ``main_share`` (hours with the main score), ``limited_mean`` (mean
    ``limited_share``), ``ratio_mean`` (mean day ratio over the low days' span) and
    ``after_step`` (the run starts in a ramp-up window).
    """
    dates = (data.times - HOUR).dt.convert_time_zone(ONS_TIME_ZONE).dt.date()
    day_dates = dates.gather(np.r_[0, np.nonzero(np.diff(data.day))[0] + 1].tolist())
    out = []
    for j, first, last in runs.select("column", "first_day", "last_day").iter_rows():
        rows = (data.day >= first) & (data.day <= last)
        hours = rows.sum()
        with np.errstate(invalid="ignore"):
            ratio = np.nanmean(adjusted[first : last + 1, j])
        out.append(
            {
                GROUP: data.nodes[GROUP][j],
                "first_date": day_dates[first],
                "last_date": day_dates[last],
                "hours": int((~np.isnan(data.target[rows, j])).sum()),
                "target_null_share": float(np.isnan(data.target[rows, j]).mean()),
                "main_share": float((~np.isnan(data.main[rows, j])).sum() / hours),
                "limited_mean": float(np.nanmean(data.limited[rows, j])),
                "ratio_mean": float(ratio),
                "after_step": bool(after_step_days[first, j]),
            }
        )
    return pl.concat([runs, pl.DataFrame(out)], how="horizontal")


def hours_mask(hour: np.ndarray, hours: Sequence[int]) -> np.ndarray:
    """``[T]`` True at the given local hours of day."""
    return np.isin(hour, list(hours))


@dataclass(frozen=True)
class DailyRatios:
    """A curve and the day ratios built on it.

    ``fit`` ``[T, N]`` (capacity factor) and ``bins`` (speed bin per hour);
    ``sums`` per local day; ``usable`` ``[D, N]`` (:func:`usable_days`); ``ratio``
    ``[D, N]``: the control-adjusted (or raw) day ratio, NaN where not usable;
    ``weight`` ``[D, N]``: Σ curve on usable days (expected output, CF × h), 0
    elsewhere, so calm days with little expected output count little.
    """

    fit: np.ndarray
    bins: np.ndarray
    n_bins: int
    sums: PeriodSums
    usable: np.ndarray
    ratio: np.ndarray
    weight: np.ndarray


def daily_ratios(
    target: np.ndarray,
    data: TrainData,
    steps: pl.DataFrame,
    regions: np.ndarray,
    pre_hours: int,
    post_hours: int,
    min_day_hours: int,
    min_expected_cf: float,
    control: bool = True,
) -> DailyRatios:
    """Fit each group's curve away from steps and build its day ratios.

    The curve leaves out ``post_hours`` after every step that adds capacity (the
    ramp-up this notebook looks for would bend it); a group stops being a control
    from ``pre_hours`` before to ``post_hours`` after any of its steps.
    ``target`` ``[T, N]`` is ``data.target`` or ``data.main``.
    """
    shape = target.shape
    adds = steps.filter(pl.col("kind") != "decrease")
    away = ~near_steps(adds, shape, 0, post_hours)
    fit, bins, n_bins = fitted_curve(target, data.speed, away)
    exclude = near_steps(steps, shape, pre_hours, post_hours)
    sums = period_sums(target, fit, exclude, regions, data.day, data.n_days)
    usable = usable_days(sums, min_day_hours, min_expected_cf)
    ratio = np.where(usable, sums.adjusted() if control else sums.raw(), np.nan)
    weight = np.where(usable & ~np.isnan(ratio), sums.expected, 0.0)

    return DailyRatios(fit, bins, n_bins, sums, usable, ratio, weight)


def predicted_deficit(
    design: np.ndarray, coef: np.ndarray, pre_weeks: int
) -> np.ndarray:
    """``[D, N]`` share of the curve's output missing by the event study's fit.

    −(design · coef) over the ramp-up weeks only (k = 0…post−1): the weeks before
    a step and the open-ended last column (the new capacity's lasting level) are
    left out. ``design`` ``[D, N, K]`` from :func:`event_design`, ``coef`` ``[K]``.
    """
    return -(design[..., pre_weeks:-1] @ coef[pre_weeks:-1])
