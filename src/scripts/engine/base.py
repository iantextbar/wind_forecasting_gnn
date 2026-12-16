"""The training engine's contract (MODEL_PLAN §C): what ``train`` and ``predict``
take and return. M4 implements them in ``engine.loop``."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from scripts.engine.tracker import Tracker
from scripts.loader.batch import BatchSource
from scripts.models.base import NeuralForecaster


@dataclass(frozen=True)
class TrainResult:
    """How training ended.

    Attributes:
        epochs: epochs run.
        best_epoch: epoch whose weights the model holds (the last one in a
            fixed-epoch refit, D-021).
        best_loss: validation training-target loss at ``best_epoch``; None
            without a select range.
        stopped_early: whether early stopping ended training.
        checkpoint: the checkpoint holding the returned weights.
        history: per-epoch metrics, as sent to the tracker.
    """

    epochs: int
    best_epoch: int
    best_loss: float | None
    stopped_early: bool
    checkpoint: Path
    history: list[dict[str, float]] = field(default_factory=list)


class Train(Protocol):
    def __call__(
        self,
        model: NeuralForecaster,
        source: BatchSource,
        origins: dict[str, np.ndarray],
        cfg: Any,
        tracker: Tracker,
        run_dir: Path,
    ) -> TrainResult:
        """Train ``model`` on ``origins["fit"]``, selecting on
        ``origins["select"]`` when present; resume from ``run_dir`` if a
        checkpoint is there. ``cfg`` is the ``trainer`` config."""
        ...


class Predict(Protocol):
    def __call__(
        self,
        model: NeuralForecaster,
        source: BatchSource,
        origins: np.ndarray,
        batch_size: int,
    ) -> np.ndarray:
        """``[O, H, N]`` capacity-factor forecasts for ``origins`` (``[O]``)."""
        ...
