"""Shared fixtures of the model-stage tests: synthetic gold and what is built on it.

Registered for the whole test suite as the plugin ``model.conftest`` (see
``pyproject.toml``), so ``tests/loader``, ``tests/edges``, ``tests/engine`` and the
rest use the same synthetic gold without copying it.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from scripts.gold.store import GoldStore
from scripts.loader.ranges import RunRanges, run_ranges
from scripts.loader.stats import StatsConfig
from scripts.loader.synthetic import SyntheticSpec, Transform, write_synthetic_gold
from scripts.loader.view import GoldView

SEED = 0

MakeGold = Callable[..., GoldStore]


@pytest.fixture(scope="session")
def synthetic_spec() -> SyntheticSpec:
    return SyntheticSpec()


@pytest.fixture(scope="session")
def make_gold(tmp_path_factory, synthetic_spec) -> MakeGold:
    """``make_gold(transform=None, spec=None, seed=SEED)``: a new synthetic gold
    in its own folder, opened."""

    def make(
        transform: Transform | None = None,
        spec: SyntheticSpec | None = None,
        seed: int = SEED,
    ) -> GoldStore:
        root: Path = tmp_path_factory.mktemp("synthetic_gold") / "gold"
        write_synthetic_gold(
            root, spec or synthetic_spec, seed=seed, transform=transform
        )
        return GoldStore.open(root)

    return make


@pytest.fixture(scope="session")
def synthetic_store(make_gold) -> GoldStore:
    """The default synthetic gold, shared read-only by every test."""
    return make_gold()


@pytest.fixture(scope="session")
def synthetic_view(synthetic_store) -> GoldView:
    return GoldView(synthetic_store)


@pytest.fixture(scope="session")
def tune_ranges(synthetic_view) -> RunRanges:
    return run_ranges(synthetic_view, "tune")


@pytest.fixture(scope="session")
def stats_config() -> StatsConfig:
    """Production keys, with a history threshold the synthetic late node misses.
    Shared: derive variants with ``dataclasses.replace``, never assign."""
    return StatsConfig(
        scaled=[
            "inputs/capacity_factor",
            "weather/u100",
            "weather/v100",
            "targets/training",
        ],
        relative=["inputs/capacity_mw"],
        target="targets/training",
        min_history_hours=500,
        std_floor=1e-3,
    )
