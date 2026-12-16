"""Fixtures of the loader tests: a data config for synthetic gold, a spy view, and
the real gold (tests on it are skipped where it is absent)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from hydra.core.config_store import ConfigStore
from omegaconf import DictConfig, OmegaConf

from scripts.conf import compose
from scripts.conf.schema import DataConfig, NodesConfig
from scripts.gold.store import GoldStore
from scripts.loader.fit import LoaderFit, fit_loader
from scripts.loader.source import GoldSource
from scripts.loader.view import GoldView
from scripts.utils.paths import DataPaths

# Short windows: synthetic gold has 2,000 hours.
LOOKBACK, HORIZON = 24, 6
# Hours: short enough that the synthetic step at hour 700 shows in both.
HALF_LIVES = (48, 120)
INPUTS = [
    "inputs/capacity_factor",
    "inputs/share_present",
    "inputs/limited_share",
    "inputs/limited_share_cnf",
    "inputs/limited_share_ene",
    "inputs/limited_share_rel",
    "inputs/capacity_mw",
]


@pytest.fixture(scope="session")
def compose_probe() -> Callable[..., DictConfig]:
    """``compose_probe(*overrides)``: the composed, validated root config, with a
    stand-in model."""
    ConfigStore.instance().store(
        group="model", name="loader_probe", node={"_target_": "loader_probe.Probe"}
    )

    def make(*overrides: str) -> DictConfig:
        return compose(["model=loader_probe", *overrides])

    return make


@pytest.fixture(scope="session")
def compose_data(compose_probe) -> Callable[..., DataConfig]:
    """``compose_data(*overrides)``: the composed ``data`` config, as the schema's
    dataclass."""

    def make(*overrides: str) -> DataConfig:
        return OmegaConf.to_object(compose_probe(*overrides).data)

    return make


@pytest.fixture(scope="session")
def data_config(stats_config) -> DataConfig:
    """``conf/data/gold.yaml``'s settings with short windows. Shared: derive
    variants with :func:`dataclasses.replace`."""
    return DataConfig(
        gold_root=None,
        nodes=NodesConfig(ids=None, rule="every node"),
        lookback=LOOKBACK,
        horizon=HORIZON,
        inputs=list(INPUTS),
        target_scale="cf_node_z",
        capacity_history_half_lives_hours=list(HALF_LIVES),
        capacity_history_dip_hours=1,
        era5_lag_hours=0,
        weather_features=False,
        local_hour_feature=False,
        stats=stats_config,
    )


@pytest.fixture(scope="session")
def tune_fit(synthetic_view, tune_ranges, data_config) -> LoaderFit:
    return fit_loader(synthetic_view, tune_ranges.fit, data_config)


@pytest.fixture(scope="session")
def tune_source(synthetic_view, tune_fit, data_config) -> GoldSource:
    return GoldSource.build(synthetic_view, tune_fit, data_config)


@pytest.fixture(scope="session")
def make_source(data_config) -> Callable[..., GoldSource]:
    """``make_source(view, fitted=None, **changes)``: a source on ``view`` with
    ``changes`` to the data config, fitted on its train split unless ``fitted``
    is given."""

    def make(view: GoldView, fitted: LoaderFit | None = None, **changes) -> GoldSource:
        cfg = replace(data_config, **changes)
        fitted = fitted or fit_loader(view, view.split("train"), cfg)
        return GoldSource.build(view, fitted, cfg)

    return make


class SpyView(GoldView):
    """A view that records every gold key read through it."""

    def __init__(self, store: GoldStore, nodes=None) -> None:
        super().__init__(store, nodes)
        self.read: set[str] = set()

    def array(self, key: str) -> np.ndarray:
        self.read.add(key)
        return super().array(key)


@pytest.fixture
def spy_view(synthetic_store) -> SpyView:
    """A fresh view of the synthetic gold that records the keys it reads."""
    return SpyView(synthetic_store)


@pytest.fixture(scope="session")
def real_store() -> GoldStore:
    """The real gold, verified; tests using it are skipped where it is absent."""
    root: Path = DataPaths.resolve().gold
    if not (root / "_gold_meta.json").exists():
        pytest.skip(f"no real gold at {root} (set WIND_GNN_DATA_ROOT)")
    store = GoldStore.open(root)
    store.verify()

    return store
