"""The contract of a neural forecaster (MODEL_PLAN §C)."""

from __future__ import annotations

from abc import ABC, abstractmethod

from torch import Tensor, nn

from scripts.edges.base import EdgeBuilder, EdgeDecay
from scripts.loader.batch import Batch, Dims, StaticContext


class NeuralForecaster(nn.Module, ABC):
    """A model trained by the engine, built from its YAML's hyperparameters.

    Built as ``(dims, context, edges, decay, **hparams)``: the edge builder and the
    decay are injected, never chosen inside the model, and a model that uses no
    graph takes None for both. Nothing in a model branches on which builder or
    decay it got (MODEL_PLAN S12).

    Args:
        dims: sizes of the batches it will see.
        context: static geometry and fitted per-node values, on the device.
        edges: which edges exist; None for a model without a graph input.
        decay: how much each edge counts; None means weight 1.
    """

    def __init__(
        self,
        dims: Dims,
        context: StaticContext,
        edges: EdgeBuilder | None = None,
        decay: EdgeDecay | None = None,
    ) -> None:
        super().__init__()
        self.dims = dims
        self.context = context
        self.edges = edges
        self.decay = decay

    @abstractmethod
    def forward(self, batch: Batch) -> Tensor:
        """``[B, H, N]`` forecasts at T + 1 … T + H in the target scale."""
