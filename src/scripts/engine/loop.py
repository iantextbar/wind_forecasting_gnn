"""The training loop every neural model runs under (D-017), and prediction.

:func:`train` is the contract of MODEL_PLAN §C (``engine.base.Train``):
- **Early stopping** (tune and dev runs): stops on the validation training-target
  loss (D-022, 2026-12-10) after ``patience`` epochs without improvement and
  returns the best epoch's weights.
- **Fixed epochs** (a D-021 refit on train + validation): exactly
  ``fixed_epochs`` epochs with no select range; the last epoch's weights.
- **Resume:** ``<run_dir>/checkpoints/last.pt`` is written at the end of every
  epoch and every ``checkpoint_minutes`` within one, with the weights, the
  optimizer, scheduler, gradient scaler and random-number states, and the loop's
  position. A run killed at any point resumes from it and, with deterministic
  algorithms on the CPU, ends with the same weights as an uninterrupted run.

Nothing here depends on which model trains: a model is a
:class:`~scripts.models.base.NeuralForecaster` that maps a batch to ``[B, H, N]``.
"""

from __future__ import annotations

import hashlib
import logging
import math
import resource
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch import Tensor, nn
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import LRScheduler, ReduceLROnPlateau

from scripts.engine import checkpoint
from scripts.engine.base import TrainResult
from scripts.engine.losses import MaskedLoss
from scripts.engine.precision import DeviceCaps, Precision, pick_precision
from scripts.engine.seed import rng_state, set_rng_state, shuffle_generator
from scripts.engine.tracker import Tracker
from scripts.loader.batch import Batch, BatchSource
from scripts.models.base import NeuralForecaster

logger = logging.getLogger(__name__)

SECONDS_PER_MINUTE = 60
BYTES_PER_MB = 2**20
# Guards the throughput of an epoch with no step left after a resume.
MIN_SECONDS = 1e-9
# Linux reports a process's peak resident memory (ru_maxrss) in KiB.
KIB_PER_MB = 2**10
# The trainer settings that make a run what it is: ``last.pt`` records them, and a
# resume under others would carry on a different run (the optimizer's restored
# state would silently overrule a new ``lr``, and ``progress.step`` counts batches
# of the old ``batch_size``). ``checkpoint_minutes``, ``precision`` and
# ``require_bf16`` may change between resumes: they do not alter what is learned.
SETUP_KEYS = (
    "batch_size",
    "lr",
    "weight_decay",
    "grad_clip_norm",
    "max_epochs",
    "patience",
    "fixed_epochs",
)
HASH_DIGITS = 12


class NonFiniteLossError(FloatingPointError):
    """A loss, a gradient or the weights became NaN or infinite; the message names
    where."""


@dataclass
class Progress:
    """Where the loop is, saved in ``last.pt``.

    Attributes:
        epoch: epochs completed.
        step: steps completed in the epoch in progress (epoch ``epoch + 1``).
        shuffle_state: the shuffling generator's state when the epoch in progress
            drew its order, so a resume draws the same order and skips ``step``
            batches of it.
        loss_total, loss_count: running sum and scored-cell count of the
            training loss in the epoch in progress.
        samples, seconds: samples and training seconds in the epoch in progress,
            for throughput.
        best_loss: lowest validation loss so far; None without a select range.
        best_epoch: epoch of the weights training returns.
        bad_epochs: epochs since ``best_epoch`` (early stopping).
        stopped_early: early stopping ended training.
        finished: training is over; a rerun returns at once.
        history: per-epoch metrics, as sent to the tracker.
    """

    epoch: int = 0
    step: int = 0
    shuffle_state: Tensor | None = None
    loss_total: float = 0.0
    loss_count: int = 0
    samples: int = 0
    seconds: float = 0.0
    best_loss: float | None = None
    best_epoch: int = 0
    bad_epochs: int = 0
    stopped_early: bool = False
    finished: bool = False
    history: list[dict[str, float]] = field(default_factory=list)


def train(
    model: NeuralForecaster,
    source: BatchSource,
    origins: Mapping[str, np.ndarray],
    cfg: Any,
    tracker: Tracker,
    run_dir: Path,
    *,
    clock: Callable[[], float] = time.monotonic,
) -> TrainResult:
    """Train ``model`` on ``origins["fit"]`` and leave it holding the returned
    weights.

    Args:
        model: the forecaster, on the device it trains on.
        source: batches of the run, on the same device.
        origins: ``"fit"`` (``[O]`` gold time indices), and ``"select"`` for
            early stopping; no ``"select"`` with ``fixed_epochs`` (D-021).
        cfg: the ``trainer`` config (``conf/trainer/``).
        tracker: receives the metrics of every epoch and a summary.
        run_dir: the run's folder; training resumes from its ``last.pt``.
        clock: seconds, for the ``checkpoint_minutes`` timer (injected in tests).
    """
    trainer = _Trainer(model, source, origins, cfg, tracker, run_dir, clock)

    return trainer.run()


def predict(
    model: NeuralForecaster,
    source: BatchSource,
    origins: np.ndarray,
    batch_size: int,
) -> np.ndarray:
    """``[O, H, N]`` float32 capacity-factor forecasts for ``origins`` (``[O]``),
    in their order.

    In fp32, whatever the training precision: forecasts are scored, and fp32 costs
    nothing that matters at inference.
    """
    dims = source.dims
    model.eval()

    forecasts = []
    with torch.no_grad():
        for batch in source.batches(origins, batch_size, shuffle=False, generator=None):
            pred = model(batch)
            forecasts.append(source.to_cf(pred.float(), batch.origin).cpu())
    if not forecasts:
        return np.empty((0, dims.horizon, dims.nodes), dtype=np.float32)

    return torch.cat(forecasts).numpy().astype(np.float32, copy=False)


class _Trainer:
    """One call of :func:`train`: the objects it builds and the loop over them."""

    def __init__(
        self,
        model: NeuralForecaster,
        source: BatchSource,
        origins: Mapping[str, np.ndarray],
        cfg: Any,
        tracker: Tracker,
        run_dir: Path,
        clock: Callable[[], float],
    ) -> None:
        self.fit, self.select = _check_origins(origins, cfg)
        self.model, self.source, self.cfg = model, source, cfg
        self.tracker, self.clock = tracker, clock
        self.folder = checkpoint.checkpoint_dir(run_dir)
        self.epochs = cfg.fixed_epochs if self.select is None else cfg.max_epochs
        self.device = _device(model)

        self.precision: Precision = pick_precision(
            cfg.precision, DeviceCaps.detect(self.device), require_bf16=cfg.require_bf16
        )
        self.loss = _loss(cfg.loss)
        self.optimizer = AdamW(
            model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
        )
        self.scheduler = _scheduler(cfg.scheduler, self.optimizer)
        self.scaler = self.precision.scaler()
        self.generator = shuffle_generator()
        self.progress = Progress()
        self.best_weights = _cpu_copy(model.state_dict())
        self.saved_at = clock()

    def run(self) -> TrainResult:
        """Train, resuming if a checkpoint is there, and return how it ended."""
        self._resume()
        progress = self.progress
        while not progress.finished:
            self._epoch()

        self.model.load_state_dict(self.best_weights)
        result = TrainResult(
            epochs=progress.epoch,
            best_epoch=progress.best_epoch,
            best_loss=progress.best_loss,
            stopped_early=progress.stopped_early,
            checkpoint=self.folder / checkpoint.BEST,
            history=list(progress.history),
        )
        summary = {
            "epochs": result.epochs,
            "best_epoch": result.best_epoch,
            "stopped_early": result.stopped_early,
        }
        if result.best_loss is not None:
            summary["best_val_loss"] = result.best_loss
        self.tracker.summary(summary)

        return result

    def _epoch(self) -> None:
        """Train one epoch (or its rest, after a resume), validate, and save."""
        progress = self.progress
        epoch = progress.epoch + 1
        lr = self.optimizer.param_groups[0]["lr"]
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        self._train_steps(epoch)

        metrics = {
            "train_loss": progress.loss_total / max(progress.loss_count, 1),
            "lr": lr,
            "samples_per_s": progress.samples / max(progress.seconds, MIN_SECONDS),
            "epoch_seconds": progress.seconds,
        }
        if self.select is not None:
            metrics["val_loss"] = self._validate(epoch)
        key, peak = peak_memory(self.device)
        metrics[key] = peak

        self._select(epoch, metrics.get("val_loss"))
        if self.scheduler is not None:
            self.scheduler.step()
        progress.epoch, progress.step = epoch, 0
        progress.loss_total, progress.loss_count = 0.0, 0
        progress.samples, progress.seconds = 0, 0.0
        progress.history.append(metrics)
        progress.finished = progress.stopped_early or epoch >= self.epochs
        logger.info(
            "epoch %d/%d: %s",
            epoch,
            self.epochs,
            ", ".join(f"{k} {v:.6g}" for k, v in metrics.items()),
        )

        # Logged before the save: a kill in between re-logs this epoch on resume,
        # which a tracker ignores at an existing step, instead of losing it.
        self.tracker.log(metrics, step=epoch)
        self._save()

    def _train_steps(self, epoch: int) -> None:
        """The training steps of ``epoch`` not yet done."""
        progress, cfg = self.progress, self.cfg
        if progress.step == 0:
            progress.shuffle_state = self.generator.get_state()
        else:
            # Mid-epoch resume: draw this epoch's order again and skip what's done.
            self.generator.set_state(progress.shuffle_state)
        batches = self.source.batches(
            self.fit, cfg.batch_size, shuffle=True, generator=self.generator
        )
        self.model.train()

        # The finished batches are built and dropped before the clock starts, so
        # the resumed epoch's throughput counts training only.
        for _ in islice(batches, progress.step):
            pass
        last = time.perf_counter()
        for batch in batches:
            total, count = self._step(batch, epoch, progress.step + 1)

            now = time.perf_counter()
            progress.step += 1
            progress.loss_total += total
            progress.loss_count += count
            progress.samples += batch.size
            progress.seconds += now - last
            last = now
            waited = self.clock() - self.saved_at
            if waited >= cfg.checkpoint_minutes * SECONDS_PER_MINUTE:
                self._save()
                last = time.perf_counter()  # throughput leaves the write out

    def _step(self, batch: Batch, epoch: int, step: int) -> tuple[float, int]:
        """One optimizer step; the batch's loss sum and scored-cell count."""
        with self.precision.autocast():
            pred = self.model(batch)
        terms = self.loss(pred, batch.y, batch.y_mask)

        # One device sync per step, so a non-finite loss is caught at the step
        # that made it, before it reaches the weights.
        total, count = torch.stack([terms.total.detach(), terms.count.float()]).tolist()
        if not math.isfinite(total):
            raise NonFiniteLossError(
                f"training loss is {total} at epoch {epoch}, step {step}"
            )

        # No scored cell: the gradient is zero, but AdamW would still apply its
        # momentum and weight decay, moving the weights on a batch with no signal.
        if count == 0:
            logger.debug("epoch %d, step %d: no scored cell, step skipped", epoch, step)
            return total, 0

        self.optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(terms.mean).backward()
        self.scaler.unscale_(self.optimizer)
        norm = nn.utils.clip_grad_norm_(
            self.model.parameters(), self.cfg.grad_clip_norm or math.inf
        )
        # A finite loss can have a non-finite gradient, and AdamW would write it
        # into the weights. The fp16 scaler drops such a step and lowers its scale
        # itself (routine there); in bf16 and fp32 nothing else would catch it.
        if not self.scaler.is_enabled() and not torch.isfinite(norm):
            raise NonFiniteLossError(
                f"gradient norm is {norm.item()} at epoch {epoch}, step {step}"
            )
        self.scaler.step(self.optimizer)
        self.scaler.update()

        return total, int(count)

    def _validate(self, epoch: int) -> float:
        """Mean training-target loss over the select range's scored cells."""
        self.model.eval()
        total, count = 0.0, 0
        with torch.no_grad():
            for batch in self.source.batches(
                self.select, self.cfg.batch_size, shuffle=False, generator=None
            ):
                with self.precision.autocast():
                    pred = self.model(batch)
                terms = self.loss(pred, batch.y, batch.y_mask)
                total += terms.total.item()
                count += int(terms.count.item())

        if count == 0:
            raise ValueError("the select range has no scored cell")
        loss = total / count
        if not math.isfinite(loss):
            raise NonFiniteLossError(f"validation loss is {loss} at epoch {epoch}")

        return loss

    def _select(self, epoch: int, val_loss: float | None) -> None:
        """Keep ``epoch``'s weights if they are the ones to return: always in a
        fixed-epoch run, on a lower validation loss otherwise."""
        progress = self.progress
        improved = val_loss is None or (
            progress.best_loss is None or val_loss < progress.best_loss
        )
        if improved:
            progress.best_loss, progress.best_epoch = val_loss, epoch
            progress.bad_epochs = 0
            self.best_weights = _cpu_copy(self.model.state_dict())
            return

        progress.bad_epochs += 1
        if progress.bad_epochs >= self.cfg.patience:
            progress.stopped_early = True
            logger.info(
                "early stop at epoch %d: no improvement on epoch %d's %.6g in %d",
                epoch,
                progress.best_epoch,
                progress.best_loss,
                progress.bad_epochs,
            )

    def _save(self) -> None:
        """Write ``last.pt``, then export ``best.pt`` from it.

        The best weights travel inside ``last.pt``, so the two files never
        disagree: a kill between the writes leaves a ``last.pt`` that rewrites
        ``best.pt`` on resume.
        """
        self._check_finite_weights()
        state = {
            "setup": self._setup(),
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": None
            if self.scheduler is None
            else self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "precision": self.precision.name,
            "rng": rng_state(self.generator),
            "progress": asdict(self.progress),
            "best_weights": self.best_weights,
        }
        checkpoint.save_atomic(state, self.folder / checkpoint.LAST)
        self._export_best()
        self.saved_at = self.clock()

    def _check_finite_weights(self) -> None:
        """Refuse to overwrite ``last.pt`` with weights that cannot be resumed from:
        every resume would load them and fail at its first step."""
        if all(torch.isfinite(p).all() for p in self.model.parameters()):
            return

        progress = self.progress
        where = (
            f"at epoch {progress.epoch + 1}, step {progress.step}"
            if progress.step
            else f"at the end of epoch {progress.epoch}"
        )
        raise NonFiniteLossError(
            f"model weights are not finite {where}; last.pt keeps the last finite state"
        )

    def _setup(self) -> dict[str, Any]:
        """What this run is, as saved in ``last.pt`` (``SETUP_KEYS``, the loss and
        scheduler nodes, and which origins it trains and selects on)."""
        setup = {key: getattr(self.cfg, key) for key in SETUP_KEYS}
        setup["loss"] = _plain(self.cfg.loss)
        setup["scheduler"] = _plain(self.cfg.scheduler)
        setup["fit_origins"] = _describe(self.fit)
        setup["select_origins"] = (
            None if self.select is None else _describe(self.select)
        )

        return setup

    def _check_setup(self, saved: dict[str, Any] | None) -> None:
        """Raise unless ``last.pt`` was written by a run set up as this one."""
        now = self._setup()
        if saved is None:
            raise ValueError(
                f"{self.folder / checkpoint.LAST} has no setup record: it was "
                "written by another version of the engine"
            )
        if differs := [key for key in now if saved.get(key) != now[key]]:
            changes = "; ".join(
                f"{key}: was {saved.get(key)!r}, now {now[key]!r}" for key in differs
            )
            raise ValueError(
                f"{self.folder} was started under another config ({changes}); "
                "resume with the same one, or use a new run folder"
            )

    def _export_best(self) -> None:
        checkpoint.save_atomic(
            {"model": self.best_weights, "epoch": self.progress.best_epoch},
            self.folder / checkpoint.BEST,
        )

    def _resume(self) -> None:
        """Restore ``last.pt`` if the run has one."""
        state = checkpoint.load(self.folder / checkpoint.LAST)
        if state is None:
            logger.info(
                "training from scratch: %d fit origins, %s",
                len(self.fit),
                "no select range"
                if self.select is None
                else f"{len(self.select)} select origins",
            )
            return

        self._check_setup(state.get("setup"))
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        if self.scheduler is not None:
            self.scheduler.load_state_dict(state["scheduler"])
        if state["precision"] == self.precision.name:
            self.scaler.load_state_dict(state["scaler"])
        else:
            # A dev run picked up on another GPU (T4 → L4): the fp16 scaler's
            # state means nothing in bf16, and the reverse starts from scratch.
            logger.warning(
                "resuming a %s run in %s: the gradient scaler starts afresh",
                state["precision"],
                self.precision.name,
            )
        set_rng_state(state["rng"], self.generator)
        self.progress = Progress(**state["progress"])
        self.best_weights = state["best_weights"]
        self._export_best()
        logger.info(
            "resumed from %s: epoch %d done, step %d of the next%s",
            self.folder / checkpoint.LAST,
            self.progress.epoch,
            self.progress.step,
            ", training finished" if self.progress.finished else "",
        )


def _check_origins(
    origins: Mapping[str, np.ndarray], cfg: Any
) -> tuple[np.ndarray, np.ndarray | None]:
    """The fit and select origins, checked against the stopping mode."""
    fit, select = origins["fit"], origins.get("select")
    if not len(fit):
        raise ValueError("no fit origins")
    if cfg.fixed_epochs is not None:
        if select is not None:
            raise ValueError(
                "fixed_epochs is a refit on train + validation (D-021): it takes "
                "no select range"
            )
        if cfg.fixed_epochs < 1:
            raise ValueError(f"fixed_epochs {cfg.fixed_epochs} must be ≥ 1")
        return fit, None

    if select is None or not len(select):
        raise ValueError(
            "early stopping needs select origins; a refit sets trainer.fixed_epochs"
        )
    if cfg.max_epochs < 1 or cfg.patience < 1:
        raise ValueError(
            f"max_epochs {cfg.max_epochs} and patience {cfg.patience} must be ≥ 1"
        )

    return fit, select


def _plain(node: Any) -> Any:
    """A config node as plain Python values, so two of them compare by value."""
    return (
        OmegaConf.to_container(node, resolve=True)
        if OmegaConf.is_config(node)
        else node
    )


def _describe(origins: np.ndarray) -> str:
    """How many origins, and a hash of them: the same set in the same order."""
    digest = hashlib.sha256(np.ascontiguousarray(origins, dtype=np.int64).tobytes())

    return f"{len(origins)} origins, sha256 {digest.hexdigest()[:HASH_DIGITS]}"


def _device(model: nn.Module) -> torch.device:
    """The device of the model's parameters."""
    parameter = next(model.parameters(), None)
    if parameter is None:
        raise ValueError(f"{type(model).__name__} has no parameters to train")

    return parameter.device


def _loss(node: Any) -> MaskedLoss:
    """The ``trainer.loss`` node, built."""
    loss = instantiate(node)
    if not isinstance(loss, MaskedLoss):
        raise TypeError(f"trainer.loss built {type(loss).__name__}, not a MaskedLoss")

    return loss


def _scheduler(node: Any, optimizer: Optimizer) -> LRScheduler | None:
    """The ``trainer.scheduler`` node built on ``optimizer``; None: constant rate.

    Stepped once per epoch. A plateau scheduler is refused: a D-021 refit has no
    validation loss to step it, so its rates could not repeat the tune run's.
    """
    if node is None:
        return None

    scheduler = instantiate(node, _partial_=True)(optimizer)
    if isinstance(scheduler, ReduceLROnPlateau):
        raise ValueError(
            "ReduceLROnPlateau needs a validation loss, which a refit has not (D-021)"
        )
    if not isinstance(scheduler, LRScheduler):
        raise TypeError(f"trainer.scheduler built {type(scheduler).__name__}")

    return scheduler


def _cpu_copy(weights: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """A copy of ``weights`` on the CPU, safe from later optimizer steps."""
    return {
        name: tensor.detach().to("cpu", copy=True) for name, tensor in weights.items()
    }


def peak_memory(device: torch.device) -> tuple[str, float]:
    """The tracker key and value (MB) of the epoch's peak memory.

    The two are not the same quantity, so they do not share a key: on a GPU,
    ``peak_memory_mb`` is what torch allocated since the epoch started; on the
    CPU, ``peak_rss_mb`` is the process's peak resident memory since it started
    (Linux), which never falls and includes everything else the process holds.
    """
    if device.type == "cuda":
        return "peak_memory_mb", torch.cuda.max_memory_allocated(device) / BYTES_PER_MB

    return "peak_rss_mb", resource.getrusage(
        resource.RUSAGE_SELF
    ).ru_maxrss / KIB_PER_MB
