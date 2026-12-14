"""What a gold channel is: one array over time and an entity axis, from silver."""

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
