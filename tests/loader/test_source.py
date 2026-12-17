"""Batches from the device: shapes, contents, no leakage, lag, D-026 features."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from scripts.loader.calendar import encodings, local_hour
from scripts.loader.fit import fit_loader
from scripts.loader.ranges import origins
from scripts.loader.source import GoldSource
from scripts.loader.view import GoldView

ROUND_TRIP_TOLERANCE = 1e-6
# An origin in validation: the fit range (train) is untouched by data after it.
ORIGIN = 1300
INPUT_FIELDS = ("x", "exists", "wind", "calendar")


def _one(source: GoldSource, origin: int):
    return next(source.batches(np.array([origin]), 1, shuffle=False, generator=None))


def _garbage(hours: slice, keys: set[str] | None = None):
    """A transform replacing ``hours`` of every array (or of ``keys``)."""

    def transform(key: str, array: np.ndarray) -> np.ndarray:
        if keys is not None and key not in keys:
            return array
        array = array.copy()
        if array.dtype == bool:
            array[hours] = ~array[hours]
        else:
            array[hours] = -7e3
        return array

    return transform


def test_batches_have_the_contract_shapes(
    tune_source, tune_fit, tune_ranges, synthetic_view
):
    dims = tune_source.dims
    starts = origins(
        synthetic_view,
        tune_ranges.fit,
        dims.lookback,
        dims.horizon,
        require_target=True,
        scale=tune_fit.target_scale(),
    )
    batches = list(tune_source.batches(starts, 64, shuffle=False, generator=None))

    for batch in batches:
        batch.check(tune_source.dims)
    assert [b.size for b in batches[:-1]] == [64] * (len(batches) - 1)
    np.testing.assert_array_equal(torch.cat([b.origin for b in batches]), starts)
    # 7 gold inputs, two capacity-history averages and the history length.
    assert tune_source.dims.features == len(tune_source.feature_names) == 10
    assert tune_source.dims.calendar == 4
    assert tune_source.context.node_ids == synthetic_view.node_ids


def test_inputs_are_the_scaled_window_ending_at_the_origin(
    tune_source, tune_fit, synthetic_view
):
    batch = _one(tune_source, ORIGIN)
    window = slice(ORIGIN - tune_source.dims.lookback + 1, ORIGIN + 1)
    cf = synthetic_view.array("inputs/capacity_factor")[window]
    stats = tune_fit.stats.channels["inputs/capacity_factor"]
    channel = tune_source.feature_names.index("inputs/capacity_factor")

    expected = np.nan_to_num((cf - stats.mean) / stats.std, nan=0.0)
    np.testing.assert_allclose(batch.x[0, :, :, channel], expected, atol=1e-6)
    np.testing.assert_array_equal(
        batch.exists[0], synthetic_view.array("inputs/exists")[window]
    )
    np.testing.assert_array_equal(
        batch.calendar[0], encodings(synthetic_view.time[window])
    )


def test_x_is_finite_and_zero_with_share_present_zero_where_missing(
    tune_source, synthetic_view
):
    x = tune_source.gold.x
    names = tune_source.feature_names
    share = x[..., names.index("inputs/share_present")]
    missing = np.isnan(synthetic_view.array("inputs/capacity_factor"))

    assert missing.any() and torch.isfinite(x).all()
    assert (share[missing] == 0).all()
    # The capacity-history channels are not gold keys: they come last, finite.
    for k, key in enumerate(names):
        if key not in synthetic_view.store.metadata["arrays"]:
            continue
        absent = np.isnan(synthetic_view.array(key))
        assert (x[..., k][absent] == 0).all(), key


def test_y_is_the_scaled_training_target_after_the_origin(
    tune_source, tune_fit, synthetic_view
):
    batch = _one(tune_source, ORIGIN)
    horizon = tune_source.dims.horizon
    target = synthetic_view.array("targets/training")[ORIGIN + 1 : ORIGIN + 1 + horizon]
    stats = tune_fit.target
    finite = np.isfinite(target)

    np.testing.assert_array_equal(batch.y_mask[0], finite)
    expected = np.where(finite, (target - stats.mean) / stats.std, 0.0)
    np.testing.assert_allclose(batch.y[0], expected, atol=1e-6)


@pytest.mark.parametrize("scale", ["cf_node_z", "mw_node_z"])
def test_truncation(make_gold, synthetic_view, make_source, data_config, scale):
    # Fitted on clean gold, so only the batch's own reading is under test.
    cfg = replace(data_config, target_scale=scale)
    fitted = fit_loader(synthetic_view, synthetic_view.split("train"), cfg)
    clean = _one(make_source(synthetic_view, fitted, target_scale=scale), ORIGIN)
    future = slice(ORIGIN + 1, None)
    after = GoldView(make_gold(transform=_garbage(future)))
    targets = slice(ORIGIN + 1, ORIGIN + 1 + data_config.horizon)
    keep = np.ones(len(synthetic_view.time), bool)
    keep[targets] = False
    beside = GoldView(make_gold(transform=_garbage(keep, {"targets/training"})))
    inside = GoldView(make_gold(transform=_garbage(targets, {"targets/training"})))

    garbled = {
        name: _one(make_source(view, fitted, target_scale=scale), ORIGIN)
        for name, view in {"after": after, "beside": beside, "inside": inside}.items()
    }

    # Garbage after T leaves every input at T unchanged.
    for field in INPUT_FIELDS:
        torch.testing.assert_close(
            getattr(garbled["after"], field),
            getattr(clean, field),
            rtol=0,
            atol=0,
            equal_nan=True,
            msg=field,
        )
    # y reads the training target at T + 1 … T + H and nothing else of it.
    torch.testing.assert_close(garbled["beside"].y, clean.y, rtol=0, atol=0)
    assert torch.equal(garbled["beside"].y_mask, clean.y_mask)
    assert not torch.equal(garbled["inside"].y, clean.y)


def test_the_main_score_target_is_never_read(spy_view, make_gold, make_source):
    source = make_source(spy_view)
    measured = GoldView(
        make_gold(transform=_garbage(slice(None), {"targets/measured"}))
    )
    starts = np.arange(source.dims.lookback, 1900, 97)

    first = list(source.batches(starts, 8, shuffle=False, generator=None))
    second = list(
        make_source(measured).batches(starts, 8, shuffle=False, generator=None)
    )

    assert "targets/measured" not in spy_view.read
    assert "targets/training" in spy_view.read
    for a, b in zip(first, second, strict=True):
        for field in ("x", "exists", "calendar", "y", "y_mask"):
            assert torch.equal(getattr(a, field), getattr(b, field)), field


@pytest.mark.parametrize("scale", ["cf_node_z", "mw_node_z"])
def test_y_converts_back_to_the_training_target(
    synthetic_view, make_source, synthetic_spec, scale
):
    source = make_source(synthetic_view, target_scale=scale)
    # NE_B's capacity steps up at hour 700: these horizons cross the step.
    step = next(n.capacity_step[0] for n in synthetic_spec.nodes if n.id == "NE_B")
    horizon = source.dims.horizon
    starts = np.arange(step - horizon - 2, step + 3)
    batch = next(source.batches(starts, len(starts), shuffle=False, generator=None))
    targets = starts[:, None] + np.arange(1, horizon + 1)
    expected = synthetic_view.array("targets/training")[targets]

    back = source.to_cf(batch.y, batch.origin)

    mask = batch.y_mask.numpy()
    np.testing.assert_allclose(
        back.numpy()[mask], expected[mask], rtol=0, atol=ROUND_TRIP_TOLERANCE
    )


def test_mw_converts_back_with_the_capacity_at_the_origin(
    synthetic_view, make_source, synthetic_spec
):
    source = make_source(synthetic_view, target_scale="mw_node_z")
    node = synthetic_view.node_ids.index("NE_B")
    step, after = next(n.capacity_step for n in synthetic_spec.nodes if n.id == "NE_B")
    origin = torch.tensor([step - 3, step + 3])
    before = synthetic_view.array("inputs/capacity_mw")[step - 3, node]
    pred = torch.zeros(2, source.dims.horizon, len(synthetic_view.node_ids))

    cf = source.to_cf(pred, origin)
    mw = cf[:, :, node] * torch.tensor([[before], [after]])

    # The same MW forecast reads as a lower CF once more capacity is known.
    torch.testing.assert_close(mw[0], mw[1])
    assert before != after


@pytest.mark.parametrize("lag", [0, 3, 12])
def test_era5_lag_reads_wind_k_hours_back(
    synthetic_view, make_source, data_config, lag
):
    changes = {"era5_lag_hours": lag, "weather_features": True}
    fitted = fit_loader(
        synthetic_view, synthetic_view.split("train"), replace(data_config, **changes)
    )
    source = make_source(synthetic_view, fitted, **changes)
    batch = _one(source, ORIGIN)

    for k, key in enumerate(("weather/u100", "weather/v100")):
        known = synthetic_view.array(key)[ORIGIN - lag]
        scaler = fitted.stats.channels[key]
        channel = source.feature_names.index(key)
        np.testing.assert_array_equal(batch.wind[0, -1, :, k], known)
        np.testing.assert_allclose(
            batch.x[0, -1, :, channel], (known - scaler.mean) / scaler.std, atol=1e-5
        )


@pytest.mark.parametrize("lag", [3, 12])
def test_lagged_wind_before_gold_is_nan(synthetic_view, make_source, data_config, lag):
    # The first origin's lagged window starts `lag` hours before gold's first hour:
    # NaN there, not the last (test) hours of gold, which a negative index would read.
    changes = {"era5_lag_hours": lag, "weather_features": True}
    fitted = fit_loader(
        synthetic_view, synthetic_view.split("train"), replace(data_config, **changes)
    )
    source = make_source(synthetic_view, fitted, **changes)
    first = source.dims.lookback - 1

    wind = _one(source, first).wind[0]

    assert torch.isnan(wind[:lag]).all()
    np.testing.assert_array_equal(
        wind[lag:, :, 0], synthetic_view.array("weather/u100")[: first + 1 - lag]
    )


def test_d026_weather_and_local_hour_can_be_features(synthetic_view, make_source):
    plain = make_source(synthetic_view)
    control = make_source(
        synthetic_view, weather_features=True, local_hour_feature=True
    )
    batch = _one(control, ORIGIN)
    hour = 2 * np.pi * local_hour(synthetic_view.time[[ORIGIN]])[0] / 24

    assert control.feature_names == (
        *plain.feature_names,
        "weather/u100",
        "weather/v100",
        "local_hour_sin",
        "local_hour_cos",
    )
    assert control.dims.features == plain.dims.features + 4
    torch.testing.assert_close(
        batch.x[0, -1, :, -2:],
        torch.tensor([np.sin(hour), np.cos(hour)], dtype=torch.float32).expand(
            len(synthetic_view.node_ids), 2
        ),
    )
    torch.testing.assert_close(
        batch.x[..., : plain.dims.features], _one(plain, ORIGIN).x
    )


def test_shuffle_follows_the_generator(tune_source):
    starts = np.arange(tune_source.dims.lookback, 600)

    def order(seed: int) -> torch.Tensor:
        generator = torch.Generator().manual_seed(seed)
        return torch.cat(
            [
                b.origin
                for b in tune_source.batches(
                    starts, 50, shuffle=True, generator=generator
                )
            ]
        )

    assert torch.equal(order(1), order(1))
    assert not torch.equal(order(1), order(2))
    assert sorted(order(1).tolist()) == starts.tolist()


def test_windows_outside_gold_are_refused(tune_source):
    dims, hours = tune_source.dims, tune_source.gold.hours
    for origin in (dims.lookback - 2, hours - dims.horizon):
        with pytest.raises(ValueError, match="origins span"):
            _one(tune_source, origin)
    _one(tune_source, dims.lookback - 1)
    _one(tune_source, hours - dims.horizon - 1)
