"""LSTM baseline without a graph (M8)."""

from __future__ import annotations

from torch import Tensor, nn

from scripts.edges.base import EdgeBuilder, EdgeDecay
from scripts.loader.batch import Dims, StaticContext
from scripts.models.nograph import PerNodeForecaster


class LSTM(PerNodeForecaster):
    """An LSTM over a node's input hours, shared by all nodes.

    The top layer's state after the last input hour (the origin T) summarises the
    window, and a linear head gives all H horizons from it at once (direct
    multi-horizon, no recursion).

    Args:
        dims, context, edges, decay: see :class:`PerNodeForecaster`.
        hidden_size: width of the hidden and cell states.
        layers: number of stacked LSTM layers, at least 1.
        dropout: probability of zeroing an activation between LSTM layers and at
            the head's input, in [0, 1).
    """

    def __init__(
        self,
        dims: Dims,
        context: StaticContext,
        edges: EdgeBuilder | None = None,
        decay: EdgeDecay | None = None,
        *,
        hidden_size: int,
        layers: int,
        dropout: float,
    ) -> None:
        super().__init__(dims, context, edges, decay)

        self.recurrent = nn.LSTM(
            input_size=dims.features,
            hidden_size=hidden_size,
            num_layers=layers,
            batch_first=True,
            # torch applies it between layers only, and warns if there is no gap.
            dropout=dropout if layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, dims.horizon)

    def encode(self, windows: Tensor) -> Tensor:
        """``[S, L, F]`` windows → ``[S, H]`` forecasts in the target scale."""
        _, (hidden, _) = self.recurrent(windows)

        return self.head(self.dropout(hidden[-1]))
