"""MLP baseline without a graph (M8)."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise

from einops import rearrange
from torch import Tensor, nn

from scripts.edges.base import EdgeBuilder, EdgeDecay
from scripts.loader.batch import Dims, StaticContext
from scripts.models.nograph import PerNodeForecaster


class MLP(PerNodeForecaster):
    """A multilayer perceptron on a node's flattened window, shared by all nodes.

    The L·F values of the window go through ReLU layers, and a linear head gives
    all H horizons at once (direct multi-horizon, no recursion). No layer
    normalises over the batch: with nodes folded into it, batch statistics would
    mix nodes.

    Args:
        dims, context, edges, decay: see :class:`PerNodeForecaster`.
        hidden_sizes: width of each hidden layer, input side first; at least one.
        dropout: probability of zeroing a hidden activation, in [0, 1).
    """

    def __init__(
        self,
        dims: Dims,
        context: StaticContext,
        edges: EdgeBuilder | None = None,
        decay: EdgeDecay | None = None,
        *,
        hidden_sizes: Sequence[int],
        dropout: float,
    ) -> None:
        super().__init__(dims, context, edges, decay)
        if not hidden_sizes:
            raise ValueError(
                "hidden_sizes is empty: that is a linear model, not an MLP"
            )

        widths = [dims.lookback * dims.features, *hidden_sizes]
        layers: list[nn.Module] = []
        for fan_in, fan_out in pairwise(widths):
            layers += [nn.Linear(fan_in, fan_out), nn.ReLU(), nn.Dropout(dropout)]
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(widths[-1], dims.horizon)

    def encode(self, windows: Tensor) -> Tensor:
        """``[S, L, F]`` windows → ``[S, H]`` forecasts in the target scale."""
        return self.head(self.body(rearrange(windows, "s l f -> s (l f)")))
