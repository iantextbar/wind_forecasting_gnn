"""Which hours a run fits on, selects on and is scored on, and its forecast origins.

All ranges are half-open slices of gold's time axis (``GoldView.time``). The test
range is reachable only through ``mode="final"`` with ``allow_test`` (D-027).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from scripts.gold.channels import published_by_now
from scripts.loader.view import GoldView

if TYPE_CHECKING:
    from scripts.loader.transforms import TargetScale

logger = logging.getLogger(__name__)

Mode = Literal["dev", "tune", "final"]
MODES: tuple[str, ...] = ("dev", "tune", "final")
TRAIN, VALIDATION, TEST = "train", "validation", "test"
TRAINING_TARGET = "targets/training"
CAPACITY = "inputs/capacity_mw"


class TestSetLocked(PermissionError):
    """The test range was asked for outside a final run with ``allow_test``."""

    __test__ = False  # not a pytest class, despite the name


@dataclass(frozen=True)
class RunRanges:
    """Gold time-index ranges of one run.

    Attributes:
        fit: hours every fitted value and the training samples come from.
        select: hours of model selection (early stopping); None in a refit, which
            trains a fixed number of epochs (D-021).
        evaluate: hours whose origins are forecast and scored.
    """

    fit: slice
    select: slice | None
    evaluate: slice


def run_ranges(
    view: GoldView,
    mode: Mode,
    *,
    allow_test: bool = False,
    fit_last_hours: int | None = None,
) -> RunRanges:
    """The ranges of a run in ``mode`` (D-020, D-021, D-027).

    - ``tune`` and ``dev``: fit on train, select and evaluate on validation;
    - ``final``: refit on train + validation, no select range, evaluate on test,
      only with ``allow_test``.

    Args:
        fit_last_hours: keep only the last hours of the fit range (dev mode's
            single year, D-012); None keeps all of it.
    """
    if mode not in MODES:
        raise ValueError(f"mode {mode!r}; expected one of {MODES}")
    if mode != "final" and allow_test:
        raise TestSetLocked(f"allow_test is only valid with mode='final', not {mode!r}")
    if mode == "final" and not allow_test:
        raise TestSetLocked(
            "a final run evaluates the test range: set run.allow_test=true (D-027)"
        )

    train, validation = view.split(TRAIN), view.split(VALIDATION)
    if mode == "final":
        if train.stop != validation.start:
            raise ValueError(f"train {train} and validation {validation} not adjacent")
        ranges = RunRanges(slice(train.start, validation.stop), None, view.split(TEST))
    else:
        ranges = RunRanges(train, validation, validation)

    if fit_last_hours is not None:
        if fit_last_hours <= 0:
            raise ValueError(f"fit_last_hours must be positive, not {fit_last_hours}")
        start = max(ranges.fit.start, ranges.fit.stop - fit_last_hours)
        ranges = RunRanges(
            slice(start, ranges.fit.stop), ranges.select, ranges.evaluate
        )

    logger.info(
        "run ranges (%s): fit %s, select %s, evaluate %s",
        mode,
        _span(ranges.fit),
        _span(ranges.select),
        _span(ranges.evaluate),
    )
    return ranges


def origins(
    view: GoldView,
    part: slice,
    lookback: int,
    horizon: int,
    *,
    require_target: bool,
    scale: TargetScale | None = None,
) -> np.ndarray:
    """``[O]`` int64 gold time indices of the forecast origins inside ``part``.

    An origin T reads inputs at T − lookback + 1 … T and targets at T + 1 … T + H.
    It is kept when
    - T and all its targets lie in ``part``: a sample never forecasts hours of the
      next split (D-020 boundaries). Inputs may reach back before ``part``, which
      is past data, but not before gold's first hour. A lagged ERA5 window
      (D-023) can reach k hours further back: ``transforms.lagged`` shifts the
      array and leaves NaN there, so it never wraps to gold's last hours;
    - with ``require_target`` (training), at least one node of the view has a
      finite training target among T + 1 … T + H (D-008) that ``scale`` is defined
      for at T: the targets ``GoldSource`` leaves unmasked, so no training batch
      is without one. Evaluation passes False and keeps every origin; the masks
      decide what is scored.

    Args:
        scale: the run's fitted target scale, with numpy arrays
            (``LoaderFit.target_scale``); required with ``require_target``.
    """
    if lookback < 1 or horizon < 1:
        raise ValueError(f"lookback {lookback} and horizon {horizon} must be ≥ 1")
    if part.step not in (None, 1):
        raise ValueError(f"part {part} must be contiguous")
    if require_target and scale is None:
        raise ValueError(
            "training origins depend on the target scale: pass "
            "scale=fitted.target_scale()"
        )

    first = max(part.start, lookback - 1)
    last = part.stop - 1 - horizon
    candidates = np.arange(first, last + 1, dtype=np.int64)
    if not require_target or not candidates.size:
        return candidates

    # Per origin and node, whether any of the next H hours has a finite target:
    # a difference of running counts.
    present = np.isfinite(view.array(TRAINING_TARGET)[part.start : part.stop])
    counts = np.zeros((present.shape[0] + 1, present.shape[1]), np.int64)
    np.cumsum(present, axis=0, out=counts[1:])
    local = candidates - part.start
    ahead = counts[local + horizon + 1] > counts[local + 1]

    published = published_by_now(np.isfinite(view.array(CAPACITY)))
    defined = scale.defined(published[candidates])
    with_target = (ahead & defined).any(axis=1)

    kept = candidates[with_target]
    # What the scale takes away is logged, so that runs on different scales show
    # that they train on different targets (an MW run drops targets of nodes that
    # have not yet published a capacity).
    logger.info(
        "origins %s, target scale %s: %d of %d have a training target; %d "
        "(origin, node) pairs with a finite target ahead are masked for lack of a "
        "published capacity",
        _span(part),
        scale.name,
        kept.size,
        candidates.size,
        int((ahead & ~defined).sum()),
    )
    return kept


def _span(part: slice | None) -> str:
    return "-" if part is None else f"[{part.start}, {part.stop})"
