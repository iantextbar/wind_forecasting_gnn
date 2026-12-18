"""Regression tests for the findings of the review of M4."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from engine_models import Clock, Killed, kill_after, poison_gradient_at
from torch.optim import AdamW

from scripts.engine import checkpoint, loop
from scripts.engine.loop import NonFiniteLossError, peak_memory, train
from scripts.engine.tracker import LogTracker

STEP_LR = {"_target_": "torch.optim.lr_scheduler.StepLR", "step_size": 1}


def finite(weights) -> bool:
    return all(torch.isfinite(w).all() for w in weights)


def last(run_dir: Path) -> dict:
    return checkpoint.load(run_dir / "checkpoints" / checkpoint.LAST)


# --- a non-finite gradient never reaches the weights or a checkpoint -------------


@pytest.mark.parametrize("clip", [5.0, None])
def test_a_non_finite_gradient_raises_before_it_reaches_the_weights(
    tmp_path, make_model, engine_source, engine_origins, trainer_cfg, clip
):
    model = make_model()
    # 5 steps per epoch: the 8th training forward is epoch 2, step 3.
    model.on_train_forward = poison_gradient_at(8, model)

    with pytest.raises(NonFiniteLossError, match="gradient.*at epoch 2, step 3"):
        train(
            model,
            engine_source,
            engine_origins,
            trainer_cfg(max_epochs=3, grad_clip_norm=clip),
            LogTracker(),
            tmp_path,
        )

    assert finite(model.state_dict().values())
    assert finite(last(tmp_path)["model"].values())


def test_fp16_skips_a_non_finite_gradient_as_its_scaler_does(
    tmp_path, make_model, engine_source, engine_origins, trainer_cfg
):
    # The scaler halves its scale and drops the step: routine in fp16, no error.
    model = make_model()
    model.on_train_forward = poison_gradient_at(8, model)

    train(
        model,
        engine_source,
        engine_origins,
        trainer_cfg(max_epochs=3, precision="fp16"),
        LogTracker(),
        tmp_path,
    )

    assert finite(model.state_dict().values())


def test_non_finite_weights_are_never_checkpointed(
    tmp_path, monkeypatch, make_model, engine_source, engine_origins, trainer_cfg
):
    steps = 0
    step = AdamW.step

    def poisoned(self, *args, **kwargs):
        nonlocal steps
        out = step(self, *args, **kwargs)
        steps += 1
        if steps == 8:
            with torch.no_grad():
                for group in self.param_groups:
                    for parameter in group["params"]:
                        parameter.fill_(float("nan"))
        return out

    monkeypatch.setattr(AdamW, "step", poisoned)
    clock = Clock()
    model = make_model()
    model.on_train_forward = clock.tick

    # A checkpoint is due after every step, the poisoned one included.
    with pytest.raises(NonFiniteLossError, match="weights.*at epoch 2, step 3"):
        train(
            model,
            engine_source,
            engine_origins,
            trainer_cfg(max_epochs=3, checkpoint_minutes=1),
            LogTracker(),
            tmp_path,
            clock=clock,
        )

    saved = last(tmp_path)
    assert (saved["progress"]["epoch"], saved["progress"]["step"]) == (1, 2)
    assert finite(saved["model"].values())


# --- a run resumes only under the config and origins it started with --------------


def killed_run(run_dir, make_model, source, origins, cfg) -> None:
    model = make_model()
    model.on_forward = kill_after(8)
    with pytest.raises(Killed):
        train(model, source, origins, cfg, LogTracker(), run_dir)


@pytest.mark.parametrize(
    "change, named",
    [
        ({"batch_size": 16}, "batch_size"),
        ({"lr": 5e-3}, "lr"),
        ({"weight_decay": 0.1}, "weight_decay"),
        ({"grad_clip_norm": None}, "grad_clip_norm"),
        ({"max_epochs": 6}, "max_epochs"),
        ({"patience": 3}, "patience"),
        ({"scheduler": STEP_LR}, "scheduler"),
        ({"loss": {"_target_": "scripts.engine.losses.MaskedMAE"}}, "loss"),
    ],
)
def test_resuming_under_another_trainer_config_is_refused(
    tmp_path, make_model, engine_source, engine_origins, trainer_cfg, change, named
):
    args = (make_model, engine_source, engine_origins)
    killed_run(tmp_path, *args, trainer_cfg(max_epochs=5))

    with pytest.raises(ValueError, match=f"another config.*{named}"):
        train(
            make_model(),
            engine_source,
            engine_origins,
            trainer_cfg(**{"max_epochs": 5, **change}),
            LogTracker(),
            tmp_path,
        )


@pytest.mark.parametrize("which", ["fit", "select"])
def test_resuming_on_other_origins_is_refused(
    tmp_path, make_model, engine_source, engine_origins, trainer_cfg, which
):
    cfg = trainer_cfg(max_epochs=5)
    killed_run(tmp_path, make_model, engine_source, engine_origins, cfg)
    other = {**engine_origins, which: engine_origins[which][:-1]}

    with pytest.raises(ValueError, match=f"another config.*{which}_origins"):
        train(make_model(), engine_source, other, cfg, LogTracker(), tmp_path)


def test_the_checkpoint_interval_may_change_between_resumes(
    tmp_path, make_model, engine_source, engine_origins, trainer_cfg
):
    killed_run(
        tmp_path, make_model, engine_source, engine_origins, trainer_cfg(max_epochs=5)
    )

    result = train(
        make_model(),
        engine_source,
        engine_origins,
        trainer_cfg(max_epochs=5, checkpoint_minutes=1, precision="fp32"),
        LogTracker(),
        tmp_path,
    )

    assert result.epochs == 5


# --- checkpoints are read without unpickling arbitrary objects -------------------


def test_a_checkpoint_with_a_foreign_object_is_not_unpickled(tmp_path):
    marker = tmp_path / "ran"

    class Payload:
        def __reduce__(self):
            return (Path.touch, (marker,))

    path = tmp_path / "last.pt"
    torch.save({"payload": Payload()}, path)

    with pytest.raises(Exception, match="weights_only|Unsupported"):
        checkpoint.load(path)
    assert not marker.exists()


# --- a batch with no scored cell does not move the weights ----------------------


class Unscored:
    """A source whose batches have no scored cell."""

    def __init__(self, source) -> None:
        self._source = source

    def __getattr__(self, name):
        return getattr(self._source, name)

    def batches(self, *args, **kwargs):
        for batch in self._source.batches(*args, **kwargs):
            yield replace(batch, y_mask=torch.zeros_like(batch.y_mask))


def test_a_batch_without_a_scored_cell_leaves_the_weights_alone(
    tmp_path, make_model, engine_source, engine_origins, trainer_cfg
):
    model = make_model()
    before = {k: v.clone() for k, v in model.state_dict().items()}

    # Weight decay and momentum would move the weights even on a zero gradient.
    train(
        model,
        Unscored(engine_source),
        {"fit": engine_origins["fit"]},
        trainer_cfg(fixed_epochs=1, weight_decay=0.5, lr=1e-2),
        LogTracker(),
        tmp_path,
    )

    after = model.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)


# --- the peak-memory metric says what it measures ---------------------------------


def test_peak_memory_is_named_for_what_it_measures(monkeypatch):
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 3 * 2**20)

    assert peak_memory(torch.device("cuda", 0)) == ("peak_memory_mb", 3.0)
    key, value = peak_memory(torch.device("cpu"))
    assert key == "peak_rss_mb" and value > 0


# --- a resumed epoch's throughput counts training only ----------------------------


def test_skipping_the_finished_batches_of_a_resumed_epoch_is_not_training_time(
    tmp_path, monkeypatch, make_model, engine_source, engine_origins, trainer_cfg
):
    # Fake seconds: building a batch costs 10, training on it 1. The loop's own
    # clock is replaced, so the test does not wait.
    now = [0.0]
    monkeypatch.setattr(loop, "time", SimpleNamespace(perf_counter=lambda: now[0]))

    class Slow(Unscored):
        def batches(self, *args, **kwargs):
            for batch in self._source.batches(*args, **kwargs):
                now[0] += 10.0
                yield batch

    def train_epoch_one(run_dir, kill=None) -> list[dict]:
        clock = Clock()
        model = make_model()

        def forward(batch) -> None:
            clock.tick(batch)
            now[0] += 1.0

        model.on_train_forward = forward
        if kill is not None:
            model.on_forward = kill_after(kill)
        cfg = trainer_cfg(max_epochs=1, checkpoint_minutes=2, patience=10)
        return train(
            model,
            Slow(engine_source),
            engine_origins,
            cfg,
            LogTracker(),
            run_dir,
            clock=clock,
        ).history

    reference = train_epoch_one(tmp_path / "reference")
    with pytest.raises(Killed):  # killed at step 4, after the checkpoint of step 2
        train_epoch_one(tmp_path / "killed", kill=3)
    resumed = train_epoch_one(tmp_path / "killed")

    # 5 steps of 10 + 1 seconds, however the epoch was split by the kill.
    assert reference[0]["epoch_seconds"] == 55.0
    assert resumed[0]["epoch_seconds"] == 55.0
