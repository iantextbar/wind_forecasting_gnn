"""Every value a run fits on data, fitted in one place on the fit range only (D-041).

Scalers, the target scale, the month × hour climatology, the regional fallback
for nodes with a short history, and the ERA5 stand-in for groups without a SIGEL
prevailing direction. :func:`fit_stats` slices each gold array to the fit range
before reading a value, so nothing outside it can reach a fitted number (D-020).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from scripts.loader.calendar import (
    HOURS_PER_DAY,
    MONTHS_PER_YEAR,
    local_hour,
    local_month,
)
from scripts.loader.view import GoldView

logger = logging.getLogger(__name__)

REGION = "region"
PREVAILING = "prevailing_from_deg"
WIND = ("weather/u100", "weather/v100")


@dataclass
class StatsConfig:
    """What :func:`fit_stats` fits; values come from ``conf/data/`` (no defaults).

    Also the schema of ``data.stats``, so ``OmegaConf.to_object`` returns one;
    not frozen, because Hydra merges into it while composing.

    Attributes:
        scaled: gold keys whose per-node mean and std are fitted (the inputs to
            z-score, and the training target for the target scale, D-039).
        relative: gold keys scaled by their per-node fit mean instead, as
            ``x / mean − 1``: installed capacity, which is constant over the fit
            range for most nodes, so a z-score would divide its next step by
            ``std_floor`` (D-039). Disjoint from ``scaled``; every mean must be
            positive.
        target: gold key of the training target; its finite hours are a node's
            history, and its month × hour means the climatology (D-024).
        min_history_hours: a node with fewer finite fit hours of a channel than
            this takes the region's pooled statistics for it (short history).
        std_floor: lower bound of a fitted std, in the channel's unit, so a node
            with a constant series is not divided by zero. A channel that is
            often constant belongs in ``relative``, not here.
    """

    scaled: list[str]
    relative: list[str]
    target: str
    min_history_hours: int
    std_floor: float


@dataclass(frozen=True)
class ChannelStats:
    """Per-node statistics of one channel over the fit range, ``[N]`` each.

    Attributes:
        mean, std: in the channel's unit; from the region where ``fallback``.
        count: finite fit hours of the node's own series.
        fallback: True where the node's history was too short.
        relative: scaled by ``mean`` rather than ``std`` (``StatsConfig.relative``).
    """

    mean: np.ndarray
    std: np.ndarray
    count: np.ndarray
    fallback: np.ndarray
    relative: bool = False

    def normalize(self, values: np.ndarray) -> np.ndarray:
        """``values`` ``[..., N]`` in the channel's unit → the model's scale:
        ``(x − mean) / std``, or ``x / mean − 1`` for a relative channel."""
        return (values - self.mean) / (self.mean if self.relative else self.std)


@dataclass(frozen=True)
class FitStats:
    """Everything fitted for one run, on ``fit`` only.

    Attributes:
        fit: the gold time-index range fitted on.
        node_ids: ``[N]``, the view's order.
        channels: gold key → :class:`ChannelStats`, for every key in
            ``StatsConfig.scaled`` and ``StatsConfig.relative``.
        climatology: ``[12, 24, N]`` float32, mean training target (capacity
            factor) by local month (index 0 = January) and local hour.
        prevailing_from_deg: ``[N]`` float32, direction the wind blows from,
            degrees clockwise from north: SIGEL's, or the fit-range ERA5 mean.
        prevailing_fitted: ``[N]`` bool, True where the ERA5 stand-in is used.
        fit_hours: ``[N]`` int64, finite training-target hours in ``fit``.
    """

    fit: slice
    node_ids: tuple[str, ...]
    channels: dict[str, ChannelStats]
    climatology: np.ndarray
    prevailing_from_deg: np.ndarray
    prevailing_fitted: np.ndarray
    fit_hours: np.ndarray


def fit_stats(view: GoldView, fit: slice, cfg: StatsConfig) -> FitStats:
    """Fit every statistic of a run on ``fit``; reads nothing outside it."""
    if not 0 <= fit.start < fit.stop <= len(view.time):
        raise ValueError(f"fit range {fit} is empty or outside gold")
    if overlap := set(cfg.scaled) & set(cfg.relative):
        raise ValueError(f"channels both z-scored and relative: {sorted(overlap)}")
    regions = view.nodes[REGION].to_numpy()

    channels = {
        key: channel_stats(
            view.array(key)[fit], regions, cfg, relative=key in cfg.relative
        )
        for key in dict.fromkeys((*cfg.scaled, *cfg.relative, cfg.target))
    }
    if bad := [k for k in cfg.relative if not (channels[k].mean > 0).all()]:
        raise ValueError(f"relative channels need a positive fit mean: {bad}")
    target = view.array(cfg.target)[fit]
    climatology = _climatology(target, view.time[fit], regions, cfg)
    prevailing, fitted = _prevailing(view, fit)

    stats = FitStats(
        fit=fit,
        node_ids=view.node_ids,
        channels={key: channels[key] for key in (*cfg.scaled, *cfg.relative)},
        climatology=climatology,
        prevailing_from_deg=prevailing,
        prevailing_fitted=fitted,
        fit_hours=channels[cfg.target].count,
    )
    short = np.asarray(view.node_ids)[channels[cfg.target].fallback]
    logger.info(
        "fit stats on [%d, %d): %d channels, %d nodes, %d below %d h (regional "
        "fallback: %s), %d ERA5 prevailing stand-ins",
        fit.start,
        fit.stop,
        len(stats.channels),
        len(view.node_ids),
        short.size,
        cfg.min_history_hours,
        short.tolist(),
        int(fitted.sum()),
    )
    return stats


def channel_stats(
    values: np.ndarray,
    regions: np.ndarray,
    cfg: StatsConfig,
    *,
    relative: bool = False,
) -> ChannelStats:
    """Per-node mean and std of one hourly series over a fit range.

    A node with fewer than ``cfg.min_history_hours`` finite hours takes the pooled
    statistics of its region's nodes with enough history (of every such node if
    its region has none); the std is floored at ``cfg.std_floor``.

    Args:
        values: ``[T_fit, N]``, already sliced to the fit range, in the series'
            unit; NaN where there is no value.
        regions: ``[N]`` region of each node.
        relative: the channel is scaled by its mean (``StatsConfig.relative``).

    Returns:
        :class:`ChannelStats` with ``[N]`` float32 mean and std, in that unit.
    """
    values = values.astype(np.float64)
    finite = np.isfinite(values)
    count = finite.sum(axis=0)
    total = np.where(finite, values, 0.0).sum(axis=0)
    squares = np.where(finite, values**2, 0.0).sum(axis=0)
    fallback = count < cfg.min_history_hours

    def moments(total, squares, count):
        mean = total / np.maximum(count, 1)
        variance = np.maximum(squares / np.maximum(count, 1) - mean**2, 0.0)
        return mean, np.sqrt(variance)

    mean, std = moments(total, squares, count)
    for region, members in _pools(regions, ~fallback).items():
        pooled_mean, pooled_std = moments(
            total[members].sum(), squares[members].sum(), count[members].sum()
        )
        replace = fallback & (regions == region)
        mean[replace], std[replace] = pooled_mean, pooled_std

    return ChannelStats(
        mean=mean.astype(np.float32),
        std=np.maximum(std, cfg.std_floor).astype(np.float32),
        count=count.astype(np.int64),
        fallback=fallback,
        relative=relative,
    )


def _pools(regions: np.ndarray, eligible: np.ndarray) -> dict[str, np.ndarray]:
    """Region → mask of the nodes its short-history nodes borrow from.

    A region's own nodes with enough history; if it has none, every such node.
    """
    if not eligible.any():
        raise ValueError(
            "no node has enough history in the fit range for any statistic; "
            "lower min_history_hours or widen the fit range"
        )

    pools = {}
    for region in np.unique(regions):
        own = eligible & (regions == region)
        pools[region] = own if own.any() else eligible

    return pools


def _climatology(
    target: np.ndarray, time: np.ndarray, regions: np.ndarray, cfg: StatsConfig
) -> np.ndarray:
    """``[12, 24, N]`` month × local-hour mean of ``target`` ``[T_fit, N]``.

    A short-history node, or a cell the node never visited in the fit range, takes
    its region's pooled cell mean; a cell no pooled node visited takes the
    region's overall mean.
    """
    cells = MONTHS_PER_YEAR * HOURS_PER_DAY
    cell = (local_month(time) - 1) * HOURS_PER_DAY + local_hour(time)
    finite = np.isfinite(target)
    values = np.where(finite, target, 0.0).astype(np.float64)

    sums = np.zeros((cells, target.shape[1]))
    counts = np.zeros((cells, target.shape[1]))
    np.add.at(sums, cell, values)
    np.add.at(counts, cell, finite)
    own = sums / np.where(counts > 0, counts, 1)
    eligible = counts.sum(axis=0) >= cfg.min_history_hours

    result = own.copy()
    for region, members in _pools(regions, eligible).items():
        cell_sum, cell_count = sums[:, members].sum(1), counts[:, members].sum(1)
        overall = cell_sum.sum() / max(cell_count.sum(), 1)
        pooled = np.where(cell_count > 0, cell_sum / np.maximum(cell_count, 1), overall)
        borrow = (~eligible[None, :] | (counts == 0)) & (regions == region)[None, :]
        result = np.where(borrow, pooled[:, None], result)

    return result.reshape(MONTHS_PER_YEAR, HOURS_PER_DAY, -1).astype(np.float32)


def _prevailing(view: GoldView, fit: slice) -> tuple[np.ndarray, np.ndarray]:
    """SIGEL's prevailing direction, else the fit-range ERA5 mean (D-004).

    The stand-in is the direction of the mean wind vector at the node, so strong
    hours weigh more than calm ones, as they do for output.
    """
    sigel = view.nodes[PREVAILING].to_numpy().astype(np.float64)
    missing = np.isnan(sigel)
    u, v = (view.array(key)[fit].astype(np.float64) for key in WIND)
    with np.errstate(invalid="ignore"):
        mean_u, mean_v = np.nanmean(u, axis=0), np.nanmean(v, axis=0)
    # The wind blows from where its vector points away from: (u, v) = −(sin, cos).
    from_deg = np.degrees(np.arctan2(-mean_u, -mean_v)) % 360.0

    if unresolved := [
        n
        for n, m, d in zip(view.node_ids, missing, from_deg, strict=True)
        if m and not np.isfinite(d)
    ]:
        raise ValueError(f"no SIGEL direction and no fit-range ERA5 wind: {unresolved}")

    prevailing = np.where(missing, from_deg, sigel).astype(np.float32)
    return prevailing, missing
