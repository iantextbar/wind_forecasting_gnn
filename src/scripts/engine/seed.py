"""Seeds and random-number states (D-011).

Training is reproducible statistically, not bit for bit: every seed is fixed, and
deterministic algorithms are a debug flag only. The run (``train/``) calls
:func:`seed_everything` with ``run.seed`` before it builds the model. The loop
then draws its shuffling order from its own generator, seeded from that seed
(:func:`shuffle_generator`), so the order depends on the seed alone and not on how
many random numbers the model's initialisation consumed.

A checkpoint holds every state :func:`rng_state` returns, so a resumed run draws
the same numbers (dropout, shuffling) as an uninterrupted one.
"""

from __future__ import annotations

import logging
import os
import random
from typing import Any

import numpy as np
import torch

logger = logging.getLogger(__name__)

# cuBLAS needs a fixed workspace to be deterministic (D-011; PyTorch's
# reproducibility notes).
CUBLAS_WORKSPACE = ":4096:8"


def seed_everything(seed: int, *, deterministic: bool) -> None:
    """Seed Python, NumPy and torch (every device) with ``seed``.

    Args:
        seed: the run seed (``run.seed``).
        deterministic: D-011's debug flag: deterministic algorithms, for checking
            a refactor or chasing a NaN on one machine, never for reported runs.
            Off, torch's defaults are restored.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds every CUDA device

    if deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = CUBLAS_WORKSPACE
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = False
    logger.info("seed %d, deterministic algorithms %s", seed, deterministic)


def shuffle_generator() -> torch.Generator:
    """A CPU generator for the training order, seeded from the seed torch was
    last given (:func:`seed_everything`)."""
    return torch.Generator().manual_seed(torch.initial_seed())


def rng_state(generator: torch.Generator) -> dict[str, Any]:
    """Every random-number state a run draws from: Python, NumPy, torch's CPU and
    CUDA generators, and the shuffling ``generator``."""
    state = {
        "python": random.getstate(),
        "numpy": _numpy_state(),
        "torch": torch.get_rng_state(),
        "shuffle": generator.get_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()

    return state


def set_rng_state(state: dict[str, Any], generator: torch.Generator) -> None:
    """Restore what :func:`rng_state` returned, ``generator`` included."""
    random.setstate(state["python"])
    np.random.set_state(_numpy_tuple(state["numpy"]))
    torch.set_rng_state(state["torch"])
    generator.set_state(state["shuffle"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def _numpy_state() -> tuple[Any, ...]:
    """NumPy's generator state with its key array as a list: plain Python values,
    so a checkpoint can be read without unpickling arbitrary objects."""
    name, keys, position, has_gauss, cached = np.random.get_state()

    return name, keys.tolist(), position, has_gauss, cached


def _numpy_tuple(state: tuple[Any, ...]) -> tuple[Any, ...]:
    """The inverse of :func:`_numpy_state`: the form ``np.random.set_state`` takes."""
    name, keys, position, has_gauss, cached = state

    return name, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached
