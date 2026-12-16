"""The groups of input channels stacked into ``Batch.x``.

Each group gives its channel names and their columns together, so a name cannot
drift from the column it labels. A new variant is a new group: the D-026 extras
are registered in :data:`OPTIONAL_GROUPS` under the ``data`` flag that turns them
on. No torch: groups work on numpy arrays, before anything goes to the device.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Protocol

import numpy as np

from scripts.loader.fit import CAPACITY
from scripts.loader.stats import ChannelStats
from scripts.loader.transforms import (
    LOCAL_HOUR_NAMES,
    WIND_KEYS,
    capacity_history,
    capacity_history_names,
    local_hour_channels,
    scale_input,
)
from scripts.loader.view import GoldView

if TYPE_CHECKING:
    from scripts.conf.schema import DataConfig


@dataclass(frozen=True)
class FeatureSource:
    """What the groups read their columns from.

    Attributes:
        view: the run's gold, T hours and N nodes.
        channels: gold key → fitted statistics, for the channels that are scaled.
        wind: ``[T, N, 2]`` ERA5 u, v at 100 m (m/s), already lagged (D-023).
    """

    view: GoldView
    channels: Mapping[str, ChannelStats]
    wind: np.ndarray


class FeatureGroup(Protocol):
    @property
    def names(self) -> tuple[str, ...]:
        """Its channels, in column order."""

    def columns(self, source: FeatureSource) -> list[np.ndarray]:
        """One finite ``[T, N]`` model input per name, in the same order."""


@dataclass(frozen=True)
class GoldInputs:
    """Gold channels, scaled where the run fitted statistics for them."""

    names: tuple[str, ...]

    def columns(self, source: FeatureSource) -> list[np.ndarray]:
        return [
            scale_input(source.view.array(key), source.channels.get(key))
            for key in self.names
        ]


@dataclass(frozen=True)
class CapacityHistory:
    """The capacity-history channels (D-039). Unit-free, so not scaled again."""

    half_lives_hours: tuple[int, ...]
    dip_hours: int

    @property
    def names(self) -> tuple[str, ...]:
        return capacity_history_names(self.half_lives_hours)

    def columns(self, source: FeatureSource) -> list[np.ndarray]:
        history = capacity_history(
            source.view.array(CAPACITY), self.half_lives_hours, dip_hours=self.dip_hours
        )

        return [history[..., k] for k in range(history.shape[-1])]


class Era5Wind:
    """ERA5 u, v as inputs, at the run's lag: the D-026 control."""

    names: ClassVar[tuple[str, ...]] = WIND_KEYS

    def columns(self, source: FeatureSource) -> list[np.ndarray]:
        return [
            scale_input(source.wind[..., k], source.channels.get(key))
            for k, key in enumerate(self.names)
        ]


class LocalHour:
    """The cyclic local hour, the same at every node: the D-026 control. Calendar
    keys are Brasília legal time (D-030), as in ``loader.calendar``."""

    names: ClassVar[tuple[str, ...]] = LOCAL_HOUR_NAMES

    def columns(self, source: FeatureSource) -> list[np.ndarray]:
        hours = local_hour_channels(source.view.time)
        shape = (len(source.view.time), len(source.view.node_ids))

        return [
            np.broadcast_to(hours[:, k, None], shape) for k in range(len(self.names))
        ]


# ``data`` flag → the group it turns on, in column order (off by default, D-018).
OPTIONAL_GROUPS: dict[str, type[FeatureGroup]] = {
    "weather_features": Era5Wind,
    "local_hour_feature": LocalHour,
}


def feature_groups(cfg: DataConfig) -> tuple[FeatureGroup, ...]:
    """The groups of ``Batch.x``, in order: ``data.inputs``, the capacity history,
    then the optional groups that ``cfg`` turns on."""
    return (
        GoldInputs(tuple(cfg.inputs)),
        CapacityHistory(
            tuple(cfg.capacity_history_half_lives_hours), cfg.capacity_history_dip_hours
        ),
        *(group() for flag, group in OPTIONAL_GROUPS.items() if getattr(cfg, flag)),
    )
