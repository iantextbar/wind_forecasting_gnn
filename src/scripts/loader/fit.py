"""Loader fitting: every value a run fits, on its fit range only (D-041, MODEL_PLAN
§A).

:func:`scripts.loader.stats.fit_stats` fits the input scalers, the climatology and
the prevailing-direction stand-in; this module adds what depends on the loader's
settings, the target scale and the capacity a node is assumed to have before it
first publishes, and slices every array to the fit range before reading it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from scripts.loader.stats import ChannelStats, FitStats, channel_stats, fit_stats
from scripts.loader.transforms import TargetScale, target_scale
from scripts.loader.view import GoldView

if TYPE_CHECKING:
    from scripts.conf.schema import DataConfig

logger = logging.getLogger(__name__)

REGION = "region"
CAPACITY = "inputs/capacity_mw"


@dataclass(frozen=True)
class LoaderFit:
    """Everything fitted for one run's loader, on ``stats.fit`` only.

    Attributes:
        stats: input scalers, climatology, prevailing directions, fit hours.
        scale: the target scale's class (``data.target_scale``).
        target: per-node statistics of ``scale.series`` over the fit range, in
            its unit (CF or MW).
        capacity_mw: ``[N]`` float32, mean capacity over the fit range (MW),
            regional where the history is short: the capacity assumed for a
            node at origins before it first published one.
    """

    stats: FitStats
    scale: type[TargetScale]
    target: ChannelStats
    capacity_mw: np.ndarray

    def target_scale(self) -> TargetScale:
        """The fitted target scale, with numpy ``[N]`` mean and std."""
        return self.scale(mean=self.target.mean, std=self.target.std)


def fit_loader(view: GoldView, fit: slice, cfg: DataConfig) -> LoaderFit:
    """Fit the loader of a run on ``fit``; reads nothing outside it.

    Args:
        cfg: the ``data`` config: ``stats``, ``target_scale``.
    """
    stats = fit_stats(view, fit, cfg.stats)
    scale = target_scale(cfg.target_scale)
    regions = view.nodes[REGION].to_numpy()

    capacity = view.array(CAPACITY)[fit]
    target = channel_stats(
        scale.series(view.array(cfg.stats.target)[fit], capacity), regions, cfg.stats
    )
    capacity_mw = channel_stats(capacity, regions, cfg.stats).mean

    logger.info(
        "loader fit on [%d, %d): target scale %s, %d nodes with a regional target "
        "scale",
        fit.start,
        fit.stop,
        scale.name,
        int(target.fallback.sum()),
    )
    return LoaderFit(stats=stats, scale=scale, target=target, capacity_mw=capacity_mw)
