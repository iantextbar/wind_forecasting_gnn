"""The no-graph neural baselines (M8), built from their shipped YAMLs on synthetic
gold: shapes, node independence, overfitting, no wind unless D-026, no leakage."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace

import numpy as np
import pytest
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from torch import Tensor

from scripts.conf import compose
from scripts.edges.base import NoDecay, NoEdges
from scripts.loader.batch import Batch
from scripts.loader.fit import fit_loader
from scripts.loader.ranges import run_ranges
from scripts.loader.source import GoldSource
from scripts.loader.transforms import WIND_KEYS
from scripts.loader.view import GoldView
from scripts.models.base import NeuralForecaster

MODELS = ("mlp", "lstm")

# Short windows and the synthetic late node's history threshold.
LOOKBACK, HORIZON = 24, 6
DATA = (
    f"data.lookback={LOOKBACK}",
    f"data.horizon={HORIZON}",
    "data.stats.min_history_hours=500",
)
# An origin in synthetic validation: changing data around it leaves the fit alone.
ORIGIN = 1300
VALIDATION = slice(1200, 1600)


def _config(name: str, *overrides: str) -> DictConfig:
    return compose([f"model={name}", *DATA, *overrides])


def _source(view: GoldView, *overrides: str) -> GoldSource:
    cfg = OmegaConf.to_object(_config(MODELS[0], *overrides).data)
    fitted = fit_loader(view, run_ranges(view, "tune").fit, cfg)

    return GoldSource.build(view, fitted, cfg)


def _build(name: str, source: GoldSource, *overrides: str) -> NeuralForecaster:
    torch.manual_seed(0)
    # Partial: instantiate would turn the context dataclass into a DictConfig.
    factory = instantiate(_config(name, *overrides).model, _partial_=True)

    return factory(source.dims, source.context)


def _batch(source: GoldSource, origins: Sequence[int]) -> Batch:
    return next(
        source.batches(np.array(origins), len(origins), shuffle=False, generator=None)
    )


def _forecast(model: NeuralForecaster, batch: Batch) -> Tensor:
    with torch.no_grad():
        return model.eval()(batch)


@pytest.fixture(scope="module")
def source(synthetic_view) -> GoldSource:
    return _source(synthetic_view)


@pytest.fixture(params=MODELS)
def name(request) -> str:
    return request.param


# --- Shapes: [B, H, N] in the target scale.


@pytest.mark.parametrize("size", [1, 5])
def test_forecast_shape_on_gold_batches(name, source, size):
    batch = _batch(source, range(ORIGIN, ORIGIN + size))

    out = _forecast(_build(name, source), batch)

    assert out.shape == (size, HORIZON, source.dims.nodes) == batch.y.shape
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()


@pytest.mark.parametrize(
    "overrides",
    [
        ("data.lookback=5", "data.horizon=3"),
        ("data.lookback=48", "data.horizon=12", "data.weather_features=true"),
        ("data.local_hour_feature=true", "data.capacity_history_half_lives_hours=[]"),
    ],
)
def test_forecast_shape_follows_dims(name, synthetic_view, overrides):
    other = _source(synthetic_view, *overrides)
    batch = _batch(other, [ORIGIN, ORIGIN + 1])

    out = _forecast(_build(name, other), batch)

    assert out.shape == (2, other.dims.horizon, other.dims.nodes)


def test_forecast_shape_with_one_lstm_layer(source):
    model = _build("lstm", source, "model.layers=1")

    assert _forecast(model, _batch(source, [ORIGIN])).shape[1] == HORIZON


# --- Node independence.


def _perturb_node(batch: Batch, node: int) -> Batch:
    """``batch`` with every per-node field of ``node`` changed."""
    generator = torch.Generator().manual_seed(node)
    x, exists, wind, y, y_mask = (
        t.clone() for t in (batch.x, batch.exists, batch.wind, batch.y, batch.y_mask)
    )
    x[:, :, node] += 1 + torch.randn(x[:, :, node].shape, generator=generator)
    exists[:, :, node] = ~exists[:, :, node]
    wind[:, :, node] = 99.0
    y[:, :, node] = 99.0
    y_mask[:, :, node] = ~y_mask[:, :, node]

    return replace(batch, x=x, exists=exists, wind=wind, y=y, y_mask=y_mask)


def test_perturbing_one_node_leaves_every_other_unchanged(name, source):
    model = _build(name, source)
    batch = _batch(source, [ORIGIN, ORIGIN + 7, ORIGIN + 19])
    before = _forecast(model, batch)

    for j in range(source.dims.nodes):
        after = _forecast(model, _perturb_node(batch, j))
        others = torch.arange(source.dims.nodes) != j
        assert torch.equal(after[..., others], before[..., others]), f"node {j}"
        assert not torch.equal(after[..., j], before[..., j]), f"node {j}"


def test_forecast_gradients_stay_inside_the_node_in_training_mode(name, source):
    model = _build(name, source).train()
    batch = _batch(source, [ORIGIN, ORIGIN + 7])
    x = batch.x.clone().requires_grad_()
    out = model(replace(batch, x=x))

    for i in range(source.dims.nodes):
        (gradient,) = torch.autograd.grad(out[..., i].sum(), x, retain_graph=True)
        others = torch.arange(source.dims.nodes) != i
        assert not gradient[:, :, others].any(), f"node {i}"
        assert gradient[:, :, i].any(), f"node {i}"


# --- Overfits a tiny problem.

OVERFIT_ORIGINS = (200, 500, 800, 1100)
OVERFIT_STEPS = 400
OVERFIT_LR = 3e-3
# Masked MSE in the z-scored target scale, where predicting the mean scores about 1.
OVERFIT_LOSS = 1e-2
SMALL = {
    "mlp": ("model.hidden_sizes=[128]", "model.dropout=0"),
    "lstm": ("model.hidden_size=48", "model.layers=1", "model.dropout=0"),
}


def test_overfits_a_tiny_problem(name, source):
    model = _build(name, source, *SMALL[name]).train()
    batch = _batch(source, OVERFIT_ORIGINS)
    assert batch.y_mask.sum() > 100
    optimizer = torch.optim.Adam(model.parameters(), lr=OVERFIT_LR)

    def loss() -> Tensor:
        return (model(batch) - batch.y)[batch.y_mask].square().mean()

    start = loss().item()
    for _ in range(OVERFIT_STEPS):
        optimizer.zero_grad()
        loss().backward()
        optimizer.step()
    with torch.no_grad():
        end = loss().item()

    assert end < OVERFIT_LOSS, f"masked MSE {start:.3f} -> {end:.4f}"


# --- Reads no wind unless the D-026 features are on.


class _Unread:
    """Stands in for a batch field: any use of it fails."""

    def __getattr__(self, attribute: str):
        raise AssertionError(f"a field that must stay unread was used ({attribute})")


@pytest.mark.parametrize("field", ["wind", "calendar"])
def test_the_field_is_never_touched(name, source, field):
    batch = _batch(source, [ORIGIN])
    model = _build(name, source)

    out = _forecast(model, replace(batch, **{field: _Unread()}))

    assert torch.equal(out, _forecast(model, batch))


def _other_wind(key: str, array: np.ndarray) -> np.ndarray:
    if key not in WIND_KEYS:
        return array
    array = array.copy()
    array[VALIDATION] = 3.0 - array[VALIDATION]
    return array


@pytest.fixture(scope="module")
def other_wind_view(make_gold) -> GoldView:
    return GoldView(make_gold(_other_wind))


@pytest.mark.parametrize("weather", [False, True])
def test_gold_wind_reaches_the_forecast_only_with_weather_features(
    name, synthetic_view, other_wind_view, weather
):
    flag = f"data.weather_features={str(weather).lower()}"
    original = _source(synthetic_view, flag)
    changed = _source(other_wind_view, flag)
    model = _build(name, original)
    batches = [_batch(s, [ORIGIN]) for s in (original, changed)]
    assert not torch.equal(batches[0].wind, batches[1].wind)

    before, after = (_forecast(model, b) for b in batches)

    assert torch.equal(before, after) is not weather


# --- No leakage (MODEL_PLAN S3).


def _garbage_after(origin: int) -> Callable[[str, np.ndarray], np.ndarray]:
    def transform(key: str, array: np.ndarray) -> np.ndarray:
        array = array.copy()
        later = slice(origin + 1, None)
        array[later] = ~array[later] if array.dtype == bool else -7e3
        return array

    return transform


@pytest.fixture(scope="module")
def truncated_source(make_gold) -> GoldSource:
    return _source(GoldView(make_gold(_garbage_after(ORIGIN))))


def test_data_after_the_origin_leaves_the_forecast_unchanged(
    name, source, truncated_source
):
    model = _build(name, source)

    before = _forecast(model, _batch(source, [ORIGIN]))
    after = _forecast(model, _batch(truncated_source, [ORIGIN]))

    assert torch.equal(after, before)


# --- A graph it would ignore is refused.


def test_accepts_the_none_builder_and_decay(name, source):
    factory = instantiate(_config(name).model, _partial_=True)

    model = factory(source.dims, source.context, NoEdges(source.context), NoDecay())

    assert model.edges is None and model.decay is None


@pytest.mark.parametrize(
    ("overrides", "group", "message"),
    [
        (("edges=full",), "edges", "edges=none"),
        (("edges/decay=distance_kernel",), "decay", "edges/decay=none"),
    ],
)
def test_refuses_a_builder_or_decay_it_would_ignore(
    name, source, overrides, group, message
):
    cfg = _config(name, *overrides)
    built = instantiate(cfg[group], _partial_=True)
    given = {group: built(source.context) if group == "edges" else built()}
    factory = instantiate(cfg.model, _partial_=True)

    with pytest.raises(ValueError, match=message):
        factory(source.dims, source.context, **given)
