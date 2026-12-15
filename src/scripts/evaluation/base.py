"""The evaluation contract (MODEL_PLAN §C): forecasts as saved, and the scorer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import polars as pl

from scripts.loader.view import GoldView


@dataclass(frozen=True)
class Forecasts:
    """A run's forecasts on one range, in capacity factor (D-022).

    Attributes:
        values: ``[O, H, N]`` float32, the forecast for origin ``origins[o]`` at
            horizon ``horizons[h]`` for node ``node_ids[n]``.
        origins: ``[O]`` int64 gold time indices.
        horizons: ``[H]`` int64, hours ahead (1 … H).
        node_ids: ``N`` ``stable_group`` ids.
        content_hash: gold's content hash; scoring against another gold is refused.
        run_key: the run that made them.
        range_name: ``validation`` or ``test``.
    """

    values: np.ndarray
    origins: np.ndarray
    horizons: np.ndarray
    node_ids: tuple[str, ...]
    content_hash: str
    run_key: str
    range_name: str

    def __post_init__(self) -> None:
        shape = (len(self.origins), len(self.horizons), len(self.node_ids))
        if self.values.shape != shape:
            raise ValueError(f"values {self.values.shape}, axes give {shape}")
        if self.values.dtype != np.float32:
            raise ValueError(f"values are {self.values.dtype}, not float32")
        if self.origins.dtype != np.int64 or self.horizons.dtype != np.int64:
            raise ValueError("origins and horizons must be int64")
        if (np.diff(self.origins) <= 0).any():
            raise ValueError("origins must be strictly increasing")
        if (self.horizons < 1).any():
            raise ValueError("horizons start at 1")


class Score(Protocol):
    def __call__(
        self,
        forecasts: Forecasts,
        view: GoldView,
        cfg: Any,
        reference: Forecasts | None = None,
    ) -> pl.DataFrame:
        """Long metric table of ``forecasts`` against ``targets/measured`` (and the
        second score), with ``n`` per row; skill against ``reference`` when given.
        ``cfg`` is the ``eval`` config."""
        ...
