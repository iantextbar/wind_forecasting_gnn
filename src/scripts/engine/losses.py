"""Masked losses on the training target (D-022): a cell that ``y_mask`` marks
missing adds nothing to the loss and gets zero gradient.

One loss for every model (D-017), chosen by ``trainer.loss``: masked MSE by
default (decided by the user, 2026-12-16), matching D-022's RMSE. A loss returns
its sum and its count of scored cells, so an epoch's loss is the mean over cells,
not over batches of different coverage.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class LossTerms:
    """A loss over one batch.

    Attributes:
        total: scalar float32, the sum over scored cells (target scale²
            for MSE, target scale for MAE).
        count: scalar long, the number of scored cells.
    """

    total: Tensor
    count: Tensor

    @property
    def mean(self) -> Tensor:
        """The mean over scored cells; 0 (with zero gradient) if none is scored."""
        return self.total / self.count.clamp(min=1)


class MaskedLoss(ABC):
    """A pointwise loss averaged over the cells ``mask`` keeps."""

    def __call__(self, pred: Tensor, y: Tensor, mask: Tensor) -> LossTerms:
        """The loss of ``pred`` against ``y`` on ``mask``.

        Args:
            pred: ``[B, H, N]`` forecasts in the target scale (any float dtype;
                computed in float32, since autocast may hand bf16 or fp16).
            y: ``[B, H, N]`` targets in the same scale; any value where masked.
            mask: ``[B, H, N]`` bool, True where ``y`` is scored.
        """
        if pred.shape != y.shape or y.shape != mask.shape:
            raise ValueError(
                f"pred {tuple(pred.shape)}, y {tuple(y.shape)} and mask "
                f"{tuple(mask.shape)} must have one shape"
            )

        # `where`, not a product with the mask: a NaN forecast or target on a
        # masked cell must neither reach the sum nor its gradient (NaN × 0 = NaN).
        error = torch.where(mask, pred.float() - y.float(), 0.0)

        return LossTerms(total=self.pointwise(error).sum(), count=mask.sum())

    @abstractmethod
    def pointwise(self, error: Tensor) -> Tensor:
        """The loss of each cell's ``error`` (0 where masked must map to 0)."""


class MaskedMSE(MaskedLoss):
    """Mean squared error over scored cells."""

    def pointwise(self, error: Tensor) -> Tensor:
        return error.square()


class MaskedMAE(MaskedLoss):
    """Mean absolute error over scored cells."""

    def pointwise(self, error: Tensor) -> Tensor:
        return error.abs()
