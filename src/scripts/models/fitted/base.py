"""The contract of a fitted baseline (MODEL_PLAN §C); numpy only."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from scripts.loader.view import GoldView


class FittedForecaster(Protocol):
    """A baseline fitted in closed form, built from its YAML's parameters.

    It reads gold through ``view`` and nothing else. Whatever it fits comes from
    ``fit`` only (D-020); a forecast at origin T reads nothing after T.
    """

    def fit(self, view: GoldView, fit: slice) -> None:
        """Fit on the gold time-index range ``fit``."""
        ...

    def predict(self, view: GoldView, origins: np.ndarray, horizon: int) -> np.ndarray:
        """``[O, H, N]`` capacity factor at T + 1 … T + H for each origin T
        (``[O]`` gold time indices); finite wherever a target is scored."""
        ...
