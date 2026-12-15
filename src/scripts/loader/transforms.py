"""Feature and target transforms between gold's units and the model's (D-039, D-040).

Plain arithmetic only, so each transform works the same on numpy arrays (fitting,
tests) and on torch tensors (batches on the device), and this module imports
without torch. Fitted values come from :mod:`scripts.loader.fit`; nothing here
fits anything.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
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


def scale_input(values: np.ndarray, stats: ChannelStats | None) -> np.ndarray:
    """``[T, N]`` gold values → model inputs, float32, finite.

    Z-scored per node with ``stats`` when given (``StatsConfig.scaled``), else
    kept as they are (shares, already in [0, 1]). NaN becomes 0 only after
    scaling, so a missing value reads as the node's mean, not as a calm (D-040);
    ``share_present`` is 0 at those hours, which tells the model.
    """
    values = values.astype(np.float32)
    if stats is not None:
        values = (values - stats.mean) / stats.std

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


@dataclass(frozen=True)
class TargetScale(ABC):
    """Capacity factor ↔ the scale the model is trained in, per node (D-039).

    Attributes:
        mean, std: ``[N]``, fitted on the fit range's :meth:`series` (in its
            unit); numpy arrays or tensors on the batches' device.
    """

    # The value of ``data.target_scale`` that picks this class.
    name: ClassVar[str]
    mean: Array
    std: Array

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

    def to_model(self, cf: Array, capacity: Array) -> Array:
        return (cf * rearrange(capacity, "b n -> b 1 n") - self.mean) / self.std

    def to_cf(self, value: Array, capacity: Array) -> Array:
        return (value * self.std + self.mean) / rearrange(capacity, "b n -> b 1 n")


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
