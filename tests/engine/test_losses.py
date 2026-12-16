"""Masked losses: hand-computed values, and no gradient through masked cells."""

from __future__ import annotations

import pytest
import torch
from hydra.utils import instantiate

from scripts.engine.losses import MaskedMAE, MaskedMSE

NAN = float("nan")


def cells():
    """One sample, two horizons, two nodes; one cell masked, holding NaN."""
    pred = torch.tensor([[[1.0, 2.0], [3.0, NAN]]], requires_grad=True)
    y = torch.tensor([[[0.0, 4.0], [3.5, NAN]]])
    mask = torch.tensor([[[True, True], [True, False]]])
    return pred, y, mask


@pytest.mark.parametrize(
    "loss, expected",
    [(MaskedMSE(), (1.0 + 4.0 + 0.25) / 3), (MaskedMAE(), (1.0 + 2.0 + 0.5) / 3)],
)
def test_masked_losses_match_hand_computation(loss, expected):
    pred, y, mask = cells()

    terms = loss(pred, y, mask)

    assert terms.count.item() == 3
    assert terms.mean.item() == pytest.approx(expected)


@pytest.mark.parametrize("loss", [MaskedMSE(), MaskedMAE()])
def test_masked_cells_get_zero_gradient(loss):
    pred, y, mask = cells()

    loss(pred, y, mask).mean.backward()

    assert torch.isfinite(pred.grad).all()
    assert pred.grad[~mask].abs().sum() == 0
    assert (pred.grad[mask] != 0).all()


def test_masked_cells_get_zero_gradient_on_a_real_batch(engine_source, engine_origins):
    batch = next(
        engine_source.batches(engine_origins["fit"], 32, shuffle=False, generator=None)
    )
    assert (~batch.y_mask).any(), "the synthetic gold should have masked targets"
    pred = torch.randn(batch.y.shape, requires_grad=True)

    MaskedMSE()(pred, batch.y, batch.y_mask).mean.backward()

    assert pred.grad[~batch.y_mask].abs().sum() == 0


def test_no_scored_cell_gives_zero_not_nan():
    pred = torch.ones(1, 2, 2, requires_grad=True)
    mask = torch.zeros(1, 2, 2, dtype=torch.bool)

    terms = MaskedMSE()(pred, torch.zeros(1, 2, 2), mask)
    terms.mean.backward()

    assert terms.mean.item() == 0 and (pred.grad == 0).all()


def test_shapes_must_agree():
    with pytest.raises(ValueError, match="one shape"):
        MaskedMSE()(torch.zeros(1, 2, 3), torch.zeros(1, 2, 3), torch.ones(1, 3, 2))


def test_low_precision_forecasts_are_scored_in_float32():
    pred = torch.tensor([[[1.0, 2.0]]], dtype=torch.bfloat16)

    terms = MaskedMSE()(pred, torch.zeros(1, 1, 2), torch.ones(1, 1, 2, dtype=bool))

    assert terms.total.dtype == torch.float32


def test_the_default_trainer_builds_masked_mse_and_no_scheduler(engine_cfg):
    assert isinstance(instantiate(engine_cfg.trainer.loss), MaskedMSE)
    assert engine_cfg.trainer.scheduler is None
