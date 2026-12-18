"""Checkpoint files of a run: where they live and how they are written.

``<run_dir>/checkpoints/last.pt`` holds everything a resume needs (weights,
optimizer, scheduler, gradient scaler, random-number states and the loop's
progress); ``best.pt`` holds the weights training returns. Both are written
atomically: a run killed mid-write (a Colab disconnect) leaves the previous file
whole, never a truncated one.
"""

from __future__ import annotations

import logging
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import torch

logger = logging.getLogger(__name__)

FOLDER = "checkpoints"
LAST = "last.pt"
BEST = "best.pt"


def checkpoint_dir(run_dir: Path) -> Path:
    """The run's checkpoint folder (MODEL_PLAN §B)."""
    return Path(run_dir) / FOLDER


def save_atomic(state: dict[str, Any], path: Path) -> None:
    """Write ``state`` to ``path`` through a temporary file in the same folder,
    flushed to disk, then renamed over ``path`` (a rename within one file system
    is atomic)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(handle, "wb") as file:
            torch.save(state, file)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    logger.debug("checkpoint written: %s", path)


def load(path: Path) -> dict[str, Any] | None:
    """The state saved at ``path``, tensors on the CPU; None if absent.

    On the CPU because random-number states must be CPU tensors; weights and
    optimizer states move to their parameters' device as they are loaded.

    Read with ``weights_only=True``, so a file replaced in a shared run folder
    (Drive) cannot run code when a run resumes. The state holds only tensors,
    plain Python values (``seed.rng_state`` keeps NumPy's as lists) and the
    ``Counter`` that schedulers like ``MultiStepLR`` keep, which is allowed.
    """
    path = Path(path)
    if not path.exists():
        return None

    with torch.serialization.safe_globals([Counter]):
        return torch.load(path, map_location="cpu", weights_only=True)
