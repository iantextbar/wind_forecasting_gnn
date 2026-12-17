"""Stand-in forecasters for the engine tests.

In its own module, so Hydra imports it by a name no other test folder shares
(every folder has a ``conftest``).
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from einops import rearrange
from torch import Tensor, nn

from scripts.loader.batch import Batch, Dims, StaticContext
from scripts.models.base import NeuralForecaster


class Killed(BaseException):
    """Stands for the process being killed: not an ``Exception``, so nothing in
    the engine can catch it by accident."""


class TinyForecaster(NeuralForecaster):
    """A linear map from the flattened window to every horizon and node: enough
    parameters to memorise a few samples.

    Test hooks, all off by default:
        dropout: on the inputs, so training draws random numbers to restore.
        on_train_forward: called with the batch at each training forward.
    """

    def __init__(
        self,
        dims: Dims,
        context: StaticContext,
        edges=None,
        decay=None,
        *,
        dropout: float = 0.0,
    ) -> None:
        super().__init__(dims, context, edges, decay)
        inputs = dims.lookback * dims.nodes * dims.features
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(inputs, dims.horizon * dims.nodes)
        self.on_train_forward: Callable[[Batch], None] | None = None
        self.on_forward: Callable[[Batch], None] | None = None

    def forward(self, batch: Batch) -> Tensor:
        if self.on_forward is not None:
            self.on_forward(batch)
        if self.training and self.on_train_forward is not None:
            self.on_train_forward(batch)

        flat = rearrange(batch.x, "b l n f -> b (l n f)")
        out = self.linear(self.dropout(flat))

        return rearrange(out, "b (h n) -> b h n", n=self.dims.nodes)


def kill_after(count: int) -> Callable[[Batch], None]:
    """A forward hook that raises :class:`Killed` on its ``count + 1``-th call."""
    calls = 0

    def hook(batch: Batch) -> None:
        nonlocal calls
        calls += 1
        if calls > count:
            raise Killed(f"killed at forward {calls}")

    return hook


def poison_at(call: int, model: TinyForecaster) -> Callable[[Batch], None]:
    """A training-forward hook that sets the bias to NaN at its ``call``-th call."""
    calls = 0

    def hook(batch: Batch) -> None:
        nonlocal calls
        calls += 1
        if calls == call:
            with torch.no_grad():
                model.linear.bias.fill_(float("nan"))

    return hook


def poison_gradient_at(call: int, model: TinyForecaster) -> Callable[[Batch], None]:
    """A training-forward hook that turns the weight's gradient into NaN, once, at
    its ``call``-th call: the loss of that step stays finite."""
    calls = 0

    def hook(batch: Batch) -> None:
        nonlocal calls
        calls += 1
        if calls == call:
            handle = model.linear.weight.register_hook(
                lambda grad: (handle.remove(), torch.full_like(grad, float("nan")))[1]
            )

    return hook


class Clock:
    """Fake minutes: one passes per training step (``tick`` as a forward hook)."""

    def __init__(self) -> None:
        self.now = 0.0

    def tick(self, batch: Batch) -> None:
        self.now += 60.0

    def __call__(self) -> float:
        return self.now
