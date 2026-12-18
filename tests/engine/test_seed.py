"""Seeds: the same seed gives the same draws, and every state round-trips."""

from __future__ import annotations

import random

import numpy as np
import torch

from scripts.engine.seed import (
    rng_state,
    seed_everything,
    set_rng_state,
    shuffle_generator,
)


def draws(generator: torch.Generator) -> tuple:
    return (
        random.random(),
        np.random.rand(),
        torch.rand(1).item(),
        torch.randperm(10, generator=generator).tolist(),
    )


def test_same_seed_same_draws_other_seed_other_draws():
    seed_everything(3, deterministic=False)
    first = draws(shuffle_generator())
    seed_everything(3, deterministic=False)
    again = draws(shuffle_generator())
    seed_everything(4, deterministic=False)
    other = draws(shuffle_generator())

    assert first == again
    assert all(a != b for a, b in zip(first, other, strict=True))


def test_shuffle_order_does_not_depend_on_what_init_consumed():
    seed_everything(3, deterministic=False)
    plain = torch.randperm(10, generator=shuffle_generator()).tolist()
    seed_everything(3, deterministic=False)
    torch.nn.Linear(100, 100)  # consumes torch's global generator
    after_init = torch.randperm(10, generator=shuffle_generator()).tolist()

    assert plain == after_init


def test_rng_state_round_trips():
    seed_everything(5, deterministic=False)
    generator = shuffle_generator()
    state = rng_state(generator)
    expected = draws(generator)

    seed_everything(99, deterministic=False)
    generator = shuffle_generator()
    set_rng_state(state, generator)

    assert draws(generator) == expected


def test_deterministic_flag_sets_and_clears_deterministic_algorithms():
    seed_everything(0, deterministic=True)
    assert torch.are_deterministic_algorithms_enabled()

    seed_everything(0, deterministic=False)
    assert not torch.are_deterministic_algorithms_enabled()
