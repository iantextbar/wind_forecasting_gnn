"""Fixtures of the engine tests: a small source on synthetic gold, its origins, the
trainer config as composed from ``conf/trainer/``, and a tiny model."""

from __future__ import annotations

import os
from collections.abc import Callable

import numpy as np
import pytest
import torch
from engine_models import TinyForecaster
from hydra.core.config_store import ConfigStore
from omegaconf import DictConfig, OmegaConf

from scripts.conf import compose
from scripts.engine.seed import seed_everything
from scripts.loader.fit import LoaderFit, fit_loader
from scripts.loader.ranges import origins
from scripts.loader.source import GoldSource

# Short windows (synthetic gold has 2,000 hours) and few origins, so a test trains
# in well under a second per epoch.
LOOKBACK, HORIZON = 24, 6
FIT_ORIGINS, SELECT_ORIGINS = 40, 16
BATCH_SIZE = 8
MODEL = "engine_tiny"


@pytest.fixture(autouse=True)
def restore_determinism():
    """``seed_everything(deterministic=True)`` changes process-wide flags; put
    them back after each test so other test folders run as usual."""
    workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    yield
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic = False
    if workspace is None:
        os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
    else:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = workspace


@pytest.fixture(scope="session")
def engine_cfg() -> DictConfig:
    """The root config with the tiny model and short windows."""
    ConfigStore.instance().store(
        group="model",
        name=MODEL,
        node={"_target_": "engine_models.TinyForecaster"},
    )

    return compose(
        [f"model={MODEL}", f"data.lookback={LOOKBACK}", f"data.horizon={HORIZON}"]
    )


@pytest.fixture(scope="session")
def engine_fit(synthetic_view, tune_ranges, engine_cfg) -> LoaderFit:
    data = OmegaConf.to_object(engine_cfg.data)

    return fit_loader(synthetic_view, tune_ranges.fit, data)


@pytest.fixture(scope="session")
def engine_source(synthetic_view, engine_fit, engine_cfg) -> GoldSource:
    data = OmegaConf.to_object(engine_cfg.data)

    return GoldSource.build(synthetic_view, engine_fit, data)


@pytest.fixture(scope="session")
def engine_origins(synthetic_view, tune_ranges, engine_fit) -> dict[str, np.ndarray]:
    """The first fit and select origins of the tune ranges."""
    scale = engine_fit.target_scale()
    fit = origins(
        synthetic_view,
        tune_ranges.fit,
        LOOKBACK,
        HORIZON,
        require_target=True,
        scale=scale,
    )
    select = origins(
        synthetic_view,
        tune_ranges.select,
        LOOKBACK,
        HORIZON,
        require_target=True,
        scale=scale,
    )

    return {"fit": fit[:FIT_ORIGINS], "select": select[:SELECT_ORIGINS]}


@pytest.fixture
def trainer_cfg(engine_cfg) -> Callable[..., DictConfig]:
    """``trainer_cfg(**changes)``: ``conf/trainer/default.yaml`` with the test's
    batch size and ``changes``."""

    def make(**changes) -> DictConfig:
        changes.setdefault("batch_size", BATCH_SIZE)
        return OmegaConf.merge(engine_cfg.trainer, changes)

    return make


@pytest.fixture
def make_model(engine_source) -> Callable[..., TinyForecaster]:
    """``make_model(seed=0, **hparams)``: seeds everything deterministically
    (D-011's debug flag, as the resume test needs), then builds the model."""

    def make(seed: int = 0, **hparams) -> TinyForecaster:
        seed_everything(seed, deterministic=True)
        return TinyForecaster(engine_source.dims, engine_source.context, **hparams)

    return make
