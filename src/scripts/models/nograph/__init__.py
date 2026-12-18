"""Neural baselines without a graph: a forecast for node n reads node n only (M8).

:class:`PerNodeForecaster` folds the nodes into the sample axis, so a subclass only
maps one node's window to its horizon and has no way to mix nodes. The weights are
shared by all nodes.

Both read ``Batch.x`` and nothing else. ``Batch.wind`` and ``Batch.calendar`` stay
unread: every model in a comparison gets the same channels (D-018), and ERA5 wind
and the local hour are added to ``x`` by the loader when the D-026 control turns
them on. A model reading either field directly would have them in every run.
"""

from __future__ import annotations

from abc import abstractmethod

from einops import rearrange
from torch import Tensor

from scripts.edges.base import EdgeBuilder, EdgeDecay, NoDecay, NoEdges
from scripts.loader.batch import Batch, Dims, StaticContext
from scripts.models.base import NeuralForecaster


class PerNodeForecaster(NeuralForecaster):
    """A forecaster applied to each node's window on its own.

    Args:
        dims: sizes of the batches it will see.
        context: static geometry; not read.
        edges: None, or the ``none`` builder the run passes by default. Any other
            builder is refused: it would be ignored, and the run would be recorded
            as using a graph it never saw.
        decay: None, or the ``none`` decay, for the same reason.
    """

    def __init__(
        self,
        dims: Dims,
        context: StaticContext,
        edges: EdgeBuilder | None = None,
        decay: EdgeDecay | None = None,
    ) -> None:
        for group, given, neutral in (
            ("edges", edges, NoEdges),
            ("edges/decay", decay, NoDecay),
        ):
            if given is not None and type(given) is not neutral:
                raise ValueError(
                    f"{type(self).__name__} uses no graph, but {group} is "
                    f"{type(given).__name__}; compose it with {group}=none"
                )
        super().__init__(dims, context)

    @abstractmethod
    def encode(self, windows: Tensor) -> Tensor:
        """``[S, L, F]`` input windows of S independent node-samples →
        ``[S, H]`` forecasts in the target scale."""

    def forward(self, batch: Batch) -> Tensor:
        """``[B, H, N]`` forecasts at T + 1 … T + H in the target scale."""
        windows = rearrange(batch.x, "b l n f -> (b n) l f")
        forecasts = self.encode(windows)

        return rearrange(forecasts, "(b n) h -> b h n", b=batch.size)
