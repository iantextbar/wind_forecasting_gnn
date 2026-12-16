"""Feature and target transforms between gold's units and the model's (D-039, D-040).

Plain arithmetic only, so each transform works the same on numpy arrays (fitting,
tests) and on torch tensors (batches on the device), and this module imports
without torch. Fitted values come from :mod:`scripts.loader.fit`; nothing here
fits anything.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, ClassVar

import numpy as np
from einops import rearrange

from scripts.loader.calendar import HOURS_PER_DAY, local_hour
from scripts.loader.stats import ChannelStats

if TYPE_CHECKING:
    from torch import Tensor

    Array = np.ndarray | Tensor

WIND_KEYS = ("weather/u100", "weather/v100")
# D-026's local-hour channels: the cyclic hour, as in loader.calendar.
LOCAL_HOUR_NAMES = ("local_hour_sin", "local_hour_cos")
# Capacity history (D-039): the capacity against its own moving average, and how
# long the node has had a history for that average to rest on.
CAPACITY_EMA_PREFIX = "capacity_vs_ema_"
HISTORY_LENGTH_NAME = "capacity_history_length"
# A node with a capacity within this many hours of gold's first hour was operating
# before gold begins: on real gold 115 groups publish at hour 0 and the next one
# at hour 1,320. A day of slack keeps a gap at the start from making one look new.
OPERATING_AT_START_HOURS = 24
# After this many half-lives of the longest average, the capacity it started
# from weighs under 1/16 of it: the average no longer depends on where it began.
SETTLED_HALF_LIVES = 4


def scale_input(values: np.ndarray, stats: ChannelStats | None) -> np.ndarray:
    """``[T, N]`` gold values → model inputs, float32, finite.

    Scaled per node with ``stats`` when given (``ChannelStats.normalize``: a
    z-score, or ``x / mean − 1`` for ``StatsConfig.relative``), else kept as they
    are (shares, already in [0, 1]). NaN becomes 0 only after
    scaling, so a missing value reads as the node's mean, not as a calm (D-040);
    ``share_present`` is 0 at those hours, which tells the model.
    """
    values = values.astype(np.float32)
    if stats is not None:
        values = stats.normalize(values)

    return np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)


def lagged(values: np.ndarray, hours: int) -> np.ndarray:
    """``values`` ``[T, ...]`` shifted ``hours`` later along time: row t holds
    row t − ``hours``, NaN where that is before gold's first hour.

    The D-023 sensitivity run: ERA5 known at t is ERA5 at t − lag, so no
    observation assimilated after t − lag reaches the model.
    """
    if hours < 0:
        raise ValueError(f"an ERA5 lag of {hours} h would read the future")
    if hours == 0:
        return values

    shifted = np.full(values.shape, np.nan, dtype=np.float32)
    shifted[hours:] = values[: values.shape[0] - hours]
    return shifted


def local_hour_channels(time: np.ndarray) -> np.ndarray:
    """``[T, 2]`` float32: sin and cos of the local hour at which each gold hour
    begins (``loader.calendar``), the D-026 control's hour-of-day input."""
    angle = 2 * np.pi * local_hour(time) / HOURS_PER_DAY

    return np.stack([np.sin(angle), np.cos(angle)], axis=1).astype(np.float32)


def capacity_known(capacity: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    """``[T, N]`` float32: the latest capacity published at or before each hour
    (MW), or ``fallback`` ``[N]`` (fitted) before a node's first one.

    Carried forward, never back: the capacity at a later hour is not known at
    an origin (D-039).
    """
    finite = np.isfinite(capacity)
    hours = np.arange(capacity.shape[0])[:, None]
    latest = np.maximum.accumulate(np.where(finite, hours, -1), axis=0)
    carried = np.take_along_axis(capacity, np.maximum(latest, 0), axis=0)

    return np.where(latest >= 0, carried, fallback[None, :]).astype(np.float32)


def capacity_history_names(half_lives_hours: Sequence[int]) -> tuple[str, ...]:
    """Names of the :func:`capacity_history` channels; none for no half-lives."""
    if not half_lives_hours:
        return ()

    return (
        *(f"{CAPACITY_EMA_PREFIX}{h}h" for h in half_lives_hours),
        HISTORY_LENGTH_NAME,
    )


def _trailing_max(values: np.ndarray, hours: int) -> np.ndarray:
    """``[T, N]``: the maximum of rows max(0, t − hours + 1) … t of ``values``."""
    out, span = values.copy(), 1
    while span < hours:
        # Each pass widens the window by up to its current width.
        step = min(span, hours - span)
        out[step:] = np.maximum(out[step:], out[:-step])
        span += step

    return out


def capacity_history(
    capacity: np.ndarray, half_lives_hours: Sequence[int], *, dip_hours: int = 1
) -> np.ndarray:
    """``[T, N, K + 1]`` float32 capacity history from ``[T, N]`` capacity (MW,
    NaN where a node publishes none): K ``capacity / EMA − 1``, then the history
    length (``capacity_history_names``).

    A step of new capacity registers months before every turbine runs (D-032), so
    the sag in the capacity factor tracks the share added recently, not the
    capacity itself. ``capacity / EMA − 1`` is that share: 0 for a steady node,
    large right after a step, back towards 0 as the average catches up. Two
    half-lives let a model tell a fresh step from an older one. The history
    length (0 → 1 over ``SETTLED_HALF_LIVES`` half-lives of the longest average)
    says how far to trust it; a node already publishing when gold begins is not
    new and reads 1 throughout.

    Both read the highest capacity of the last ``dip_hours`` hours (1: the
    capacity itself). ``capacity_mw`` counts only the members that published, and
    ONS at times republishes a lower value for days or a month; without this,
    the return to the old level would read as new capacity. A drop that lasts is
    seen ``dip_hours`` − 1 hours late.

    Computed once over gold's whole axis, from each node's first published
    capacity on, and causal: row t uses rows ≤ t only (the latest capacity is
    carried forward, never back, as in :func:`capacity_known`), so no origin loses
    hours to a window. Before its first capacity a node reads 0 ("no change
    known") with a history length of 0, so a late node keeps every origin.
    """
    if not half_lives_hours:
        return np.empty((*capacity.shape, 0), np.float32)
    if min(half_lives_hours) < 1:
        raise ValueError(f"half-lives {list(half_lives_hours)} must be ≥ 1 hour")
    if dip_hours < 1:
        raise ValueError(f"dip_hours {dip_hours} must be ≥ 1")

    hours, nodes = capacity.shape
    index = np.arange(hours)[:, None]
    latest = np.maximum.accumulate(np.where(np.isfinite(capacity), index, -1), axis=0)
    started = latest >= 0
    carried = np.take_along_axis(capacity, np.maximum(latest, 0), axis=0)
    level_known = _trailing_max(np.where(started, carried, -np.inf), dip_hours)
    # 1.0 stands in before the first capacity: those hours are zeroed below.
    known = np.where(started, level_known, 1.0).astype(np.float64)

    channels = []
    for half_life in half_lives_hours:
        # A weight of 1 until a node has published restarts the average at each
        # of those hours, so it starts at the first real capacity.
        weight = np.ones_like(known)
        weight[1:] = np.where(started[:-1], 1.0 - 0.5 ** (1.0 / half_life), 1.0)
        average = np.empty_like(known)
        level = np.zeros(nodes)
        for t in range(hours):
            level += weight[t] * (known[t] - level)
            average[t] = level
        channels.append(np.where(started, known / average - 1.0, 0.0))

    first = np.where(started.any(axis=0), np.argmax(started, axis=0), hours)
    length = np.clip(index - first[None, :], 0, None) * started
    settled = SETTLED_HALF_LIVES * max(half_lives_hours)
    operating = first[None, :] < OPERATING_AT_START_HOURS
    channels.append(np.where(operating, started, np.minimum(length / settled, 1.0)))

    return np.stack(channels, axis=-1).astype(np.float32)


@dataclass(frozen=True)
class TargetScale(ABC):
    """Capacity factor ↔ the scale the model is trained in, per node (D-039).

    Attributes:
        mean, std: ``[N]``, fitted on the fit range by :meth:`fit`; numpy arrays
            or tensors on the batches' device.
        fallback: ``[N]`` bool, True where the node's history was too short and
            ``mean`` and ``std`` are its region's, in capacity factor whatever
            the scale: pooled MW would give a small and a large node the same
            MW. None: no such node.
    """

    # The value of ``data.target_scale`` that picks this class.
    name: ClassVar[str]
    mean: Array
    std: Array
    fallback: Array | None = None

    @classmethod
    def fit(
        cls,
        cf: np.ndarray,
        capacity: np.ndarray,
        stats: Callable[[np.ndarray], ChannelStats],
    ) -> ChannelStats:
        """The per-node statistics of this scale, from ``[T_fit, N]`` capacity
        factor and capacity (MW). ``stats`` fits one ``[T_fit, N]`` series."""
        return stats(cls.series(cf, capacity))

    def defined(self, published: Array) -> Array:
        """``[B, N]`` bool: whether a target can be put in this scale at origins
        where ``published`` ``[B, N]`` says the node has published a capacity."""
        return published | True

    @staticmethod
    @abstractmethod
    def series(cf: np.ndarray, capacity: np.ndarray) -> np.ndarray:
        """``[T, N]`` the hourly quantity whose per-node mean and std are fitted,
        from capacity factor and capacity (MW) at the same hours."""

    @abstractmethod
    def to_model(self, cf: Array, capacity: Array) -> Array:
        """``[B, H, N]`` capacity factor → target scale.

        Args:
            capacity: ``[B, N]`` MW known at each sample's origin.
        """

    @abstractmethod
    def to_cf(self, value: Array, capacity: Array) -> Array:
        """Inverse of :meth:`to_model` with the same ``capacity`` ``[B, N]``."""


@dataclass(frozen=True)
class CfNodeZ(TargetScale):
    """Capacity factor z-scored per node: the default (D-039)."""

    name: ClassVar[str] = "cf_node_z"

    @staticmethod
    def series(cf: np.ndarray, capacity: np.ndarray) -> np.ndarray:
        return cf

    def to_model(self, cf: Array, capacity: Array) -> Array:
        return (cf - self.mean) / self.std

    def to_cf(self, value: Array, capacity: Array) -> Array:
        return value * self.std + self.mean


@dataclass(frozen=True)
class MwNodeZ(TargetScale):
    """Output in MW z-scored per node, D-039's alternative.

    The MW of hour T + h is its capacity factor times the capacity known at the
    origin T, not the capacity at T + h: that is not known at T, and using it
    would make :meth:`to_cf` impossible without looking ahead. Both differ only
    while capacity changes inside the horizon.
    """

    name: ClassVar[str] = "mw_node_z"

    @staticmethod
    def series(cf: np.ndarray, capacity: np.ndarray) -> np.ndarray:
        return cf * capacity

    @classmethod
    def fit(
        cls,
        cf: np.ndarray,
        capacity: np.ndarray,
        stats: Callable[[np.ndarray], ChannelStats],
    ) -> ChannelStats:
        mw = stats(cls.series(cf, capacity))
        # Over the same hours as the MW series, so the same nodes fall back.
        pooled = stats(np.where(np.isfinite(capacity), cf, np.nan))

        return replace(
            mw,
            mean=np.where(mw.fallback, pooled.mean, mw.mean),
            std=np.where(mw.fallback, pooled.std, mw.std),
        )

    def defined(self, published: Array) -> Array:
        # Before a node's first capacity the capacity is an assumption, and it
        # would scale a real target. It cancels out for a node whose statistics
        # are in capacity factor.
        return published if self.fallback is None else published | self.fallback

    def _moments(self, capacity: Array) -> tuple[Array, Array]:
        """MW mean and std, ``[N]`` or ``[B, 1, N]``, given ``capacity``
        ``[B, 1, N]``."""
        if self.fallback is None:
            return self.mean, self.std
        unit = 1 + self.fallback * (capacity - 1)

        return self.mean * unit, self.std * unit

    def to_model(self, cf: Array, capacity: Array) -> Array:
        capacity = rearrange(capacity, "b n -> b 1 n")
        mean, std = self._moments(capacity)

        return (cf * capacity - mean) / std

    def to_cf(self, value: Array, capacity: Array) -> Array:
        capacity = rearrange(capacity, "b n -> b 1 n")
        mean, std = self._moments(capacity)

        return (value * std + mean) / capacity


# ``data.target_scale`` → class: a scale is chosen by a string in the data config
# (``DataConfig.target_scale``); a new one is a subclass here and its name.
TARGET_SCALES: dict[str, type[TargetScale]] = {
    scale.name: scale for scale in (CfNodeZ, MwNodeZ)
}


def target_scale(name: str) -> type[TargetScale]:
    """The class of ``data.target_scale`` ``name``."""
    if name not in TARGET_SCALES:
        raise ValueError(
            f"target_scale {name!r}; expected one of {sorted(TARGET_SCALES)}"
        )
    return TARGET_SCALES[name]
