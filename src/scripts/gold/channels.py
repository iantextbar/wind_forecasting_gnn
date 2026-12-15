"""What a gold channel is, and the registry of the channels gold holds.

A channel is one array over time and an entity axis, built from one silver column.
Adding an hourly channel means a silver column and one entry in :data:`CHANNELS`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass(frozen=True, kw_only=True)
class ChannelSpec:
    """One array ``<role>/<name>.npy`` built from one silver column.

    Attributes:
        role: folder of the array; inputs and targets never share one.
        name: file name, without ``.npy``.
        table: silver table holding the column.
        column: silver column.
        unit: physical unit of the values (``-`` for a ratio).
        axes: named axes of the array, ``[T, N]`` by default.
        description: what a value means.
        null_value: stored where silver is null; None keeps NaN (D-040).
        finish: transform of the whole ``[T, N]`` array. It may use past rows
            only: the value at hour t depends on nothing after t.
    """

    role: Literal["inputs", "targets", "weather"]
    name: str
    table: str
    column: str
    unit: str
    axes: tuple[str, ...] = ("time", "node")
    description: str
    null_value: float | None = None
    finish: Callable[[np.ndarray], np.ndarray] | None = None

    @property
    def key(self) -> str:
        return f"{self.role}/{self.name}"


def published_by_now(published: np.ndarray) -> np.ndarray:
    """``exists``: true from the first hour a group published a row, ``[T, N]`` bool.

    A running "or" over past hours only: whether a silent group comes back is not
    known at t (D-040).

    Args:
        published: ``[T, N]`` count of the members that published at each hour.
    """
    return np.logical_or.accumulate(published > 0, axis=0)


def _input(
    name: str, column: str, unit: str, description: str, **kwargs
) -> ChannelSpec:
    return ChannelSpec(
        role="inputs",
        name=name,
        table="node_hour",
        column=column,
        unit=unit,
        description=description,
        **kwargs,
    )


def _share(name: str, description: str) -> ChannelSpec:
    # 0 where silver is null: nothing is present or known to be limited there
    # (D-018, D-038).
    return _input(name, name, "-", description, null_value=0.0)


def _target(name: str, column: str, description: str) -> ChannelSpec:
    return ChannelSpec(
        role="targets",
        name=name,
        table="node_hour",
        column=column,
        unit="-",
        description=description,
    )


def _wind(name: str, description: str) -> ChannelSpec:
    return ChannelSpec(
        role="weather",
        name=name,
        table="node_weather_hour",
        column=name,
        unit="m/s",
        description=description,
    )


CHANNELS: tuple[ChannelSpec, ...] = (
    _input(
        "capacity_factor",
        "input_capacity_factor",
        "-",
        "output over capacity of the members passing the causal rules",
    ),
    _input(
        "capacity_mw",
        "capacity_mw",
        "MW",
        "capacity of the members that published at the hour",
    ),
    _share("share_present", "share of capacity_mw that capacity_factor covers"),
    _share("limited_share", "share of capacity_mw under a curtailment limit"),
    _share("limited_share_cnf", "limited_share, reliability reason (CNF)"),
    _share("limited_share_ene", "limited_share, energy reason (ENE)"),
    _share("limited_share_rel", "limited_share, external reason (REL)"),
    _input(
        "exists",
        "members_published",
        "bool",
        "the group has published a row at or before the hour",
        finish=published_by_now,
    ),
    _target("measured", "target_capacity_factor", "main score target (D-022)"),
    _target(
        "training",
        "target_capacity_factor_train",
        "training target: ONS's estimate on limited hours (D-022)",
    ),
    _wind("u100", "ERA5 eastward wind at 100 m, instantaneous at the hour"),
    _wind("v100", "ERA5 northward wind at 100 m, instantaneous at the hour"),
)
