"""Batches of one run, sliced on the device from gold's tensors (MODEL_PLAN §C).

A batch is B forecast origins. Origin T reads inputs at T − L + 1 … T and
training targets at T + 1 … T + H, by index into :class:`DeviceGold`; windows are
never materialised in advance (D-008).
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor

from scripts.loader.batch import Batch, Dims, StaticContext
from scripts.loader.device import DeviceGold, to_device
from scripts.loader.fit import LoaderFit
from scripts.loader.transforms import TargetScale
from scripts.loader.view import GoldView

if TYPE_CHECKING:
    from scripts.conf.schema import DataConfig

logger = logging.getLogger(__name__)


class GoldSource:
    """:class:`~scripts.loader.batch.BatchSource` over one run's gold tensors.

    Args:
        gold: the run's tensors, on the device.
        scale: the fitted target scale, with ``[N]`` tensors on the same device.
        context: static context, on the same device.
        lookback: L, input hours per sample.
        horizon: H, forecast hours per sample.
    """

    def __init__(
        self,
        gold: DeviceGold,
        scale: TargetScale,
        context: StaticContext,
        lookback: int,
        horizon: int,
    ) -> None:
        if lookback < 1 or horizon < 1:
            raise ValueError(f"lookback {lookback} and horizon {horizon} must be ≥ 1")
        self.gold = gold
        self.scale = scale
        self._context = context
        self._dims = Dims(
            nodes=context.nodes,
            features=len(gold.feature_names),
            lookback=lookback,
            horizon=horizon,
            calendar=len(gold.calendar_names),
        )
        device = gold.x.device
        # Offsets of a window from its origin: inputs end at it, targets follow.
        self._inputs = torch.arange(-lookback + 1, 1, device=device)
        self._targets = torch.arange(1, horizon + 1, device=device)

    @classmethod
    def build(
        cls,
        view: GoldView,
        fitted: LoaderFit,
        cfg: DataConfig,
        device: torch.device | str = "cpu",
    ) -> GoldSource:
        """The source of a run on ``view``, with the values in ``fitted``.

        Args:
            cfg: the ``data`` config (``lookback``, ``horizon`` and what
                :func:`~scripts.loader.device.to_device` reads).
        """
        scale = fitted.target_scale()
        on_device = replace(
            scale,
            mean=torch.as_tensor(scale.mean, device=device),
            std=torch.as_tensor(scale.std, device=device),
            fallback=torch.as_tensor(scale.fallback, device=device),
        )

        return cls(
            gold=to_device(view, fitted, cfg, device),
            scale=on_device,
            context=StaticContext.build(view, fitted.stats, device),
            lookback=cfg.lookback,
            horizon=cfg.horizon,
        )

    @property
    def dims(self) -> Dims:
        return self._dims

    @property
    def context(self) -> StaticContext:
        return self._context

    @property
    def feature_names(self) -> tuple[str, ...]:
        """The F channels of ``Batch.x``, in order."""
        return self.gold.feature_names

    @property
    def device(self) -> torch.device:
        return self.gold.x.device

    def batches(
        self,
        origins: np.ndarray,
        batch_size: int,
        *,
        shuffle: bool,
        generator: torch.Generator | None,
    ) -> Iterator[Batch]:
        """Batches over ``origins`` (``[O]`` gold time indices), in order unless
        ``shuffle``; the last one may be smaller.

        Args:
            generator: a CPU generator for the shuffled order (seeded by the
                engine, D-011); None uses torch's global one.
        """
        if batch_size < 1:
            raise ValueError(f"batch_size {batch_size} must be ≥ 1")
        # A copy: batch.origin must not share memory with the caller's array.
        indices = torch.tensor(np.asarray(origins), dtype=torch.long)
        self._check_origins(indices)
        # split() of an empty tensor is one empty chunk, and a masked mean over
        # a batch of no samples is NaN.
        if not len(indices):
            return
        if shuffle:
            indices = indices[torch.randperm(len(indices), generator=generator)]

        for chunk in indices.to(self.device).split(batch_size):
            yield self._batch(chunk)

    def to_cf(self, pred: Tensor, origin: Tensor) -> Tensor:
        """``[B, H, N]`` forecasts in the target scale → capacity factor, with the
        capacity known at each ``origin`` ``[B]`` (causal, D-039)."""
        capacity = self.gold.capacity[origin.to(self.device)]

        return self.scale.to_cf(pred, capacity)

    def _batch(self, origin: Tensor) -> Batch:
        """The batch of ``origin`` ``[B]`` (long, on the device)."""
        inputs = origin[:, None] + self._inputs  # [B, L]
        targets = origin[:, None] + self._targets  # [B, H]
        gold = self.gold

        defined = self.scale.defined(gold.capacity_published[origin])  # [B, N]
        y_mask = gold.target_mask[targets] & defined[:, None, :]
        y = self.scale.to_model(gold.target[targets], gold.capacity[origin])

        return Batch(
            origin=origin,
            x=gold.x[inputs],
            exists=gold.exists[inputs],
            wind=gold.wind[inputs],
            calendar=gold.calendar[inputs],
            y=torch.where(y_mask, y, 0.0),
            y_mask=y_mask,
        )

    def _check_origins(self, origins: Tensor) -> None:
        """Every window must lie inside gold's axis: a sample never wraps around
        or reads padding."""
        if origins.ndim != 1:
            raise ValueError(f"origins must be [O], not {tuple(origins.shape)}")
        if not len(origins):
            return
        first, last = int(origins.min()), int(origins.max())
        lowest, highest = (
            self.dims.lookback - 1,
            self.gold.hours - 1 - self.dims.horizon,
        )
        if first < lowest or last > highest:
            raise ValueError(
                f"origins span [{first}, {last}]; windows of L = {self.dims.lookback}"
                f", H = {self.dims.horizon} fit gold for [{lowest}, {highest}] only"
            )
