"""Config composition and validation (Hydra Compose API, dataclass schemas)."""

from __future__ import annotations

import pytest
from hydra.core.config_store import ConfigStore
from hydra.errors import ConfigCompositionException
from omegaconf import OmegaConf

from scripts.conf import ConfigError, compose
from scripts.loader.stats import StatsConfig
from scripts.models.base import NeuralForecaster


class ToyModel(NeuralForecaster):
    """A model with one required and one optional hyperparameter."""

    def __init__(self, dims, context, edges=None, decay=None, *, hidden, depth=1):
        super().__init__(dims, context, edges, decay)
        self.hidden, self.depth = hidden, depth

    def forward(self, batch):
        raise NotImplementedError


class FittedToy:
    """A fitted baseline: no edge builder, no decay."""

    def __init__(self, *, order=1):
        self.order = order


TOY = f"{__name__}.ToyModel"
FITTED = f"{__name__}.FittedToy"


@pytest.fixture(scope="module", autouse=True)
def toy_models():
    # Test-only options of the model group, without files in the package.
    store = ConfigStore.instance()
    store.store(group="model", name="toy", node={"_target_": TOY, "hidden": 8})
    store.store(group="model", name="toy_typo", node={"_target_": TOY, "hiden": 8})
    store.store(group="model", name="toy_bare", node={"_target_": TOY})
    store.store(
        group="model",
        name="toy_injected",
        node={"_target_": TOY, "hidden": 8, "context": 1},
    )
    store.store(group="model", name="ghost", node={"_target_": "scripts.nope.Model"})
    store.store(group="model", name="fitted_toy", node={"_target_": FITTED})


def test_compose_validates_a_model():
    cfg = compose(["model=toy"])

    assert cfg.model._target_ == TOY and cfg.model.hidden == 8
    assert cfg.edges._target_ == "scripts.edges.base.NoEdges"
    assert cfg.decay._target_ == "scripts.edges.base.NoDecay"
    assert cfg.run.mode == "dev" and cfg.run.allow_test is False
    assert isinstance(OmegaConf.to_object(cfg.data.stats), StatsConfig)


def test_overrides_swap_and_set_values():
    cfg = compose(["model=toy", "+model.depth=3", "run=tune", "data.horizon=6"])

    assert (cfg.model.depth, cfg.run.mode, cfg.data.horizon) == (3, "tune", 6)


def test_a_missing_model_fails_clearly():
    with pytest.raises(ConfigCompositionException, match="You must specify 'model'"):
        compose([])


@pytest.mark.parametrize(
    ("overrides", "error", "message"),
    [
        (["model=toy", "data.bogus=1"], ConfigCompositionException, "data.bogus"),
        (
            ["model=toy", "+data.bogus=1"],
            ConfigError,
            "Key 'bogus' not in 'DataConfig'",
        ),
        (["model=toy", "+trainer.lr_typo=1"], ConfigError, "lr_typo"),
        (["model=toy", "+model.hiden=1"], ConfigError, "unknown keys \\['hiden'\\]"),
        (["model=toy_typo"], ConfigError, "unknown keys \\['hiden'\\]"),
        (["model=toy", "+edges.radius=3"], ConfigError, "edges: unknown keys"),
        (["model=toy", "+decay.ell=3"], ConfigError, "decay: unknown keys"),
        (["model=toy", "data.lookback=abc"], ConfigCompositionException, "lookback"),
    ],
)
def test_unknown_keys_and_bad_values_fail(overrides, error, message):
    with pytest.raises(error, match=message):
        compose(overrides)


@pytest.mark.parametrize(
    ("model", "message"),
    [
        ("toy_bare", "needs \\['hidden'\\]"),
        ("toy_injected", "passed in by the run"),
        ("ghost", "cannot import 'scripts.nope.Model'"),
    ],
)
def test_model_nodes_match_their_target(model, message):
    with pytest.raises(ConfigError, match=message):
        compose([f"model={model}"])


def test_bad_run_mode_fails():
    with pytest.raises(ConfigError, match="run.mode"):
        compose(["model=toy", "run.mode=sweep"])


def test_every_shipped_group_option_composes():
    for option in ("run=dev", "run=tune", "run=final", "tracking=log", "edges=none"):
        compose(["model=toy", option])


def test_edges_and_decay_are_checked_only_for_a_model_that_takes_them():
    ghosts = ["edges._target_=scripts.nope.Edges", "decay._target_=scripts.nope.Decay"]

    compose(["model=fitted_toy", *ghosts])
    with pytest.raises(ConfigError, match="edges: cannot import"):
        compose(["model=toy", *ghosts])
