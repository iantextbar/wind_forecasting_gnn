"""The training loop: learning, stopping, resuming, checkpoints, shuffling,
non-finite losses and what reaches the tracker (MODEL_PLAN §E, M4)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
from engine_models import Killed, kill_after, poison_at

from scripts.engine import checkpoint
from scripts.engine.loop import NonFiniteLossError, predict, train
from scripts.engine.tracker import LogTracker

# Overfitting: few samples, a high rate, many epochs.
OVERFIT_ORIGINS, OVERFIT_EPOCHS, OVERFIT_LR = 4, 150, 1e-2
# The loss must fall below this share of the first epoch's.
OVERFIT_SHARE = 1e-3
# Metrics that measure the machine, not the training: they differ between runs.
TIMING = {"samples_per_s", "epoch_seconds", "peak_memory_mb"}


def logs(tracker: LogTracker) -> list[tuple[int, dict[str, float]]]:
    return [(e["step"], e["metrics"]) for kind, e in tracker.events if kind == "log"]


def learned(history: list[dict[str, float]]) -> list[dict[str, float]]:
    return [{k: v for k, v in epoch.items() if k not in TIMING} for epoch in history]


def validation_loss(model, source, select: np.ndarray) -> float:
    """The masked MSE over ``select``'s scored cells, computed here."""
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for batch in source.batches(select, 8, shuffle=False, generator=None):
            error = torch.where(batch.y_mask, model(batch) - batch.y, 0.0)
            total += error.square().sum().item()
            count += int(batch.y_mask.sum())
    return total / count


def weights_equal(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_overfits_a_tiny_problem(
    tmp_path, make_model, engine_source, engine_origins, trainer_cfg
):
    fit = engine_origins["fit"][:OVERFIT_ORIGINS]
    cfg = trainer_cfg(
        fixed_epochs=OVERFIT_EPOCHS, lr=OVERFIT_LR, batch_size=OVERFIT_ORIGINS
    )

    result = train(
        make_model(), engine_source, {"fit": fit}, cfg, LogTracker(), tmp_path
    )

    first, last = result.history[0]["train_loss"], result.history[-1]["train_loss"]
    assert last < OVERFIT_SHARE * first, (first, last)


def test_early_stopping_restores_the_best_weights(
    tmp_path, make_model, engine_source, engine_origins, trainer_cfg
):
    # A few fit samples and a high rate: validation loss soon rises.
    origins = {**engine_origins, "fit": engine_origins["fit"][:OVERFIT_ORIGINS]}
    cfg = trainer_cfg(lr=OVERFIT_LR, patience=3, max_epochs=100)
    model = make_model()

    result = train(model, engine_source, origins, cfg, LogTracker(), tmp_path)

    val = [epoch["val_loss"] for epoch in result.history]
    assert result.stopped_early and result.epochs < cfg.max_epochs
    assert result.best_epoch == int(np.argmin(val)) + 1 < result.epochs
    assert result.epochs == result.best_epoch + cfg.patience
    assert result.best_loss == min(val)
    # The model holds the best epoch's weights, which best.pt holds too ...
    best = torch.load(result.checkpoint, weights_only=True)
    assert best["epoch"] == result.best_epoch
    assert weights_equal(model.state_dict(), best["model"])
    # ... and they give the best epoch's validation loss again.
    assert validation_loss(model, engine_source, origins["select"]) == pytest.approx(
        result.best_loss, rel=1e-6
    )


def test_fixed_epochs_runs_exactly_n_with_no_select_range(
    tmp_path, make_model, engine_source, engine_origins, trainer_cfg
):
    cfg = trainer_cfg(fixed_epochs=3, patience=1)
    model = make_model()

    result = train(
        model,
        engine_source,
        {"fit": engine_origins["fit"]},
        cfg,
        LogTracker(),
        tmp_path,
    )

    assert (result.epochs, result.best_epoch) == (3, 3)
    assert result.best_loss is None and not result.stopped_early
    assert [set(epoch) & {"val_loss"} for epoch in result.history] == [set()] * 3
    best = torch.load(result.checkpoint, weights_only=True)
    assert weights_equal(model.state_dict(), best["model"])


def test_the_stopping_mode_must_match_the_ranges(
    tmp_path, make_model, engine_source, engine_origins, trainer_cfg
):
    with pytest.raises(ValueError, match="takes no select range"):
        train(
            make_model(),
            engine_source,
            engine_origins,
            trainer_cfg(fixed_epochs=2),
            LogTracker(),
            tmp_path,
        )
    with pytest.raises(ValueError, match="early stopping needs select origins"):
        train(
            make_model(),
            engine_source,
            {"fit": engine_origins["fit"]},
            trainer_cfg(),
            LogTracker(),
            tmp_path,
        )


@pytest.mark.parametrize(
    "forwards, resumes_at",
    [
        (3, (0, 2)),  # killed at epoch 1, step 4: redoes step 3
        (6, (0, 4)),  # killed validating epoch 1: redoes step 5 and validation
        (17, (2, 2)),  # killed at epoch 3, step 4: redoes step 3
    ],
)
def test_resume_after_a_kill_is_identical(
    tmp_path,
    make_model,
    engine_source,
    engine_origins,
    trainer_cfg,
    forwards,
    resumes_at,
):
    # 5 training and 2 validation forwards per epoch; a mid-epoch checkpoint
    # every 2 steps (a clock that moves a minute per training step); dropout and
    # a scheduler whose next rate depends on its own state (milestones), so
    # every state of the checkpoint matters.
    cfg = trainer_cfg(
        max_epochs=5,
        patience=10,
        checkpoint_minutes=2,
        scheduler={
            "_target_": "torch.optim.lr_scheduler.MultiStepLR",
            "milestones": [2],
            "gamma": 0.5,
        },
    )
    hparams = {"dropout": 0.2}

    reference = make_model(**hparams)
    expected = train(
        reference,
        engine_source,
        engine_origins,
        cfg,
        LogTracker(),
        tmp_path / "reference",
    )

    run_dir = tmp_path / "killed"
    clock = Clock()
    model = make_model(**hparams)
    model.on_train_forward = clock.tick
    model.on_forward = kill_after(forwards)
    with pytest.raises(Killed):
        train(
            model,
            engine_source,
            engine_origins,
            cfg,
            LogTracker(),
            run_dir,
            clock=clock,
        )
    progress = checkpoint.load(run_dir / "checkpoints" / "last.pt")["progress"]
    assert (progress["epoch"], progress["step"]) == resumes_at

    # A new process: seeded again, another initialisation, the same run folder.
    resumed = make_model(seed=123, **hparams)
    result = train(resumed, engine_source, engine_origins, cfg, LogTracker(), run_dir)

    assert weights_equal(resumed.state_dict(), reference.state_dict())
    assert learned(result.history) == learned(expected.history)
    assert (result.epochs, result.best_epoch) == (expected.epochs, expected.best_epoch)


class Clock:
    """Fake minutes: one passes per training step."""

    def __init__(self) -> None:
        self.now = 0.0

    def tick(self, batch) -> None:
        self.now += 60.0

    def __call__(self) -> float:
        return self.now


def test_checkpoints_every_epoch_and_every_checkpoint_minutes(
    tmp_path, monkeypatch, make_model, engine_source, engine_origins, trainer_cfg
):
    saved: list[tuple[int, int]] = []
    save = checkpoint.save_atomic

    def spy(state, path):
        if Path(path).name == checkpoint.LAST:
            saved.append((state["progress"]["epoch"], state["progress"]["step"]))
        save(state, path)

    monkeypatch.setattr(checkpoint, "save_atomic", spy)
    clock = Clock()
    model = make_model()
    model.on_train_forward = clock.tick

    # 5 steps per epoch, a minute each; a checkpoint is due after 2.5 minutes.
    train(
        model,
        engine_source,
        engine_origins,
        trainer_cfg(max_epochs=2, checkpoint_minutes=2.5),
        LogTracker(),
        tmp_path,
        clock=clock,
    )

    assert saved == [(0, 3), (1, 0), (1, 3), (2, 0)]


def test_a_checkpoint_holds_every_state(
    tmp_path, make_model, engine_source, engine_origins, trainer_cfg
):
    # fp16, so the gradient scaler is on and has a state to keep.
    cfg = trainer_cfg(
        max_epochs=1,
        precision="fp16",
        scheduler={"_target_": "torch.optim.lr_scheduler.StepLR", "step_size": 1},
    )
    train(make_model(), engine_source, engine_origins, cfg, LogTracker(), tmp_path)

    state = checkpoint.load(tmp_path / "checkpoints" / "last.pt")

    assert {
        "model",
        "optimizer",
        "scheduler",
        "scaler",
        "rng",
        "progress",
        "best_weights",
    } <= set(state)
    assert state["optimizer"]["state"] and state["scheduler"]["last_epoch"] == 1
    assert state["scaler"]["scale"] > 0 and state["precision"] == "fp16"
    assert {"python", "numpy", "torch", "shuffle"} <= set(state["rng"])
    assert state["progress"]["epoch"] == 1 and state["progress"]["finished"]


def test_checkpoints_are_written_atomically(tmp_path, monkeypatch):
    path = tmp_path / "checkpoints" / "last.pt"
    checkpoint.save_atomic({"epoch": 1}, path)
    before = path.read_bytes()

    def interrupted(state, file):
        file.write(b"half a checkpoint")
        raise Killed("killed mid-write")

    monkeypatch.setattr(torch, "save", interrupted)
    with pytest.raises(Killed):
        checkpoint.save_atomic({"epoch": 2}, path)

    assert path.read_bytes() == before
    assert list(path.parent.iterdir()) == [path]


def test_a_finished_run_returns_without_training(
    tmp_path, make_model, engine_source, engine_origins, trainer_cfg
):
    cfg = trainer_cfg(max_epochs=2)
    first = train(
        make_model(), engine_source, engine_origins, cfg, LogTracker(), tmp_path
    )

    model = make_model(seed=7)
    model.on_forward = kill_after(0)
    again = train(model, engine_source, engine_origins, cfg, LogTracker(), tmp_path)

    assert learned(again.history) == learned(first.history)
    assert again.best_epoch == first.best_epoch


@pytest.mark.parametrize("seed", [0, 1])
def test_the_same_seed_gives_the_same_shuffling_order(
    tmp_path, make_model, engine_source, engine_origins, trainer_cfg, seed
):
    def order(run: str, seed: int) -> list[list[int]]:
        seen: list[int] = []
        model = make_model(seed=seed)
        model.on_train_forward = lambda batch: seen.extend(batch.origin.tolist())
        train(
            model,
            engine_source,
            engine_origins,
            trainer_cfg(max_epochs=2),
            LogTracker(),
            tmp_path / run,
        )
        count = len(engine_origins["fit"])
        return [seen[:count], seen[count:]]

    first, again, other = order("a", seed), order("b", seed), order("c", seed + 10)

    assert first == again
    assert first != other
    assert first[0] != first[1]  # a new order every epoch
    for epoch in first:
        assert sorted(epoch) == sorted(engine_origins["fit"].tolist())


def test_a_non_finite_loss_names_its_epoch_and_step(
    tmp_path, make_model, engine_source, engine_origins, trainer_cfg
):
    model = make_model()
    # 5 steps per epoch: the 8th training forward is epoch 2, step 3.
    model.on_train_forward = poison_at(8, model)

    with pytest.raises(NonFiniteLossError, match="at epoch 2, step 3"):
        train(
            model,
            engine_source,
            engine_origins,
            trainer_cfg(max_epochs=3),
            LogTracker(),
            tmp_path,
        )


def test_the_tracker_receives_loss_rate_throughput_and_memory(
    tmp_path, make_model, engine_source, engine_origins, trainer_cfg
):
    tracker = LogTracker()

    result = train(
        make_model(),
        engine_source,
        engine_origins,
        trainer_cfg(max_epochs=3, lr=2e-3),
        tracker,
        tmp_path,
    )

    logged = logs(tracker)
    assert [step for step, _ in logged] == [1, 2, 3]
    for _, metrics in logged:
        assert {
            "train_loss",
            "val_loss",
            "lr",
            "samples_per_s",
            "epoch_seconds",
            "peak_memory_mb",
        } <= set(metrics)
        assert all(math.isfinite(v) for v in metrics.values())
        assert metrics["lr"] == 2e-3
        assert metrics["samples_per_s"] > 0 and metrics["peak_memory_mb"] > 0
    assert [m for _, m in logged] == result.history
    summary = [e["values"] for kind, e in tracker.events if kind == "summary"]
    assert summary == [
        {
            "epochs": 3,
            "best_epoch": result.best_epoch,
            "stopped_early": False,
            "best_val_loss": result.best_loss,
        }
    ]


def test_an_epoch_stepped_scheduler_changes_the_rate(
    tmp_path, make_model, engine_source, engine_origins, trainer_cfg
):
    cfg = trainer_cfg(
        max_epochs=3,
        scheduler={
            "_target_": "torch.optim.lr_scheduler.StepLR",
            "step_size": 1,
            "gamma": 0.5,
        },
    )

    result = train(
        make_model(), engine_source, engine_origins, cfg, LogTracker(), tmp_path
    )

    assert [epoch["lr"] for epoch in result.history] == [1e-3, 5e-4, 2.5e-4]


def test_a_plateau_scheduler_is_refused(
    tmp_path, make_model, engine_source, engine_origins, trainer_cfg
):
    cfg = trainer_cfg(
        scheduler={"_target_": "torch.optim.lr_scheduler.ReduceLROnPlateau"}
    )

    with pytest.raises(ValueError, match="refit has not"):
        train(make_model(), engine_source, engine_origins, cfg, LogTracker(), tmp_path)


def test_predict_gives_capacity_factor_in_origin_order(
    make_model, engine_source, engine_origins
):
    model = make_model()
    origins = engine_origins["select"][::-1].copy()

    forecasts = predict(model, engine_source, origins, batch_size=5)

    dims = engine_source.dims
    assert forecasts.shape == (len(origins), dims.horizon, dims.nodes)
    assert forecasts.dtype == np.float32
    batch = next(
        engine_source.batches(origins, len(origins), shuffle=False, generator=None)
    )
    with torch.no_grad():
        expected = engine_source.to_cf(model(batch), batch.origin).numpy()
    np.testing.assert_allclose(forecasts, expected, rtol=1e-6)
    empty = predict(model, engine_source, origins[:0], batch_size=5)
    assert empty.shape == (0, dims.horizon, dims.nodes)
