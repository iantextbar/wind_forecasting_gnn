"""Loader fitting reads the fit range only, for every target scale."""

from __future__ import annotations

from dataclasses import fields, replace

import numpy as np
import pytest

from scripts.loader.fit import LoaderFit, fit_loader
from scripts.loader.stats import ChannelStats, FitStats
from scripts.loader.transforms import CfNodeZ, MwNodeZ
from scripts.loader.view import GoldView


def _garbage_outside(fit: slice):
    """A transform that replaces every hourly value outside ``fit``."""

    def transform(key: str, array: np.ndarray) -> np.ndarray:
        array = array.copy()
        outside = np.ones(len(array), bool)
        outside[fit] = False
        if array.dtype == bool:
            array[outside] = ~array[outside]
        else:
            array[outside] = 1e4 * (1 + np.arange(outside.sum()))[:, None]
        return array

    return transform


def _assert_same(a, b, path="fit") -> None:
    """Field-by-field equality of nested dataclasses, dicts and arrays."""
    if isinstance(a, LoaderFit | FitStats | ChannelStats):
        for f in fields(a):
            _assert_same(getattr(a, f.name), getattr(b, f.name), f"{path}.{f.name}")
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for key in a:
            _assert_same(a[key], b[key], f"{path}[{key}]")
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b, err_msg=path)
    else:
        assert a == b, path


@pytest.mark.parametrize("scale", ["cf_node_z", "mw_node_z"])
def test_fit_is_unchanged_by_data_outside_the_fit_range(
    make_gold, synthetic_view, tune_ranges, data_config, scale
):
    cfg = replace(data_config, target_scale=scale)
    fit = tune_ranges.fit
    garbled = GoldView(make_gold(transform=_garbage_outside(fit)))

    clean = fit_loader(synthetic_view, fit, cfg)
    dirty = fit_loader(garbled, fit, cfg)

    assert not np.array_equal(
        garbled.array("targets/training")[fit.stop :],
        synthetic_view.array("targets/training")[fit.stop :],
        equal_nan=True,
    )
    _assert_same(clean, dirty)


def test_mw_target_statistics_are_those_of_cf_times_capacity(
    synthetic_view, tune_ranges, data_config
):
    cfg = replace(data_config, target_scale="mw_node_z")
    fit = tune_ranges.fit

    fitted = fit_loader(synthetic_view, fit, cfg)

    mw = (
        synthetic_view.array("targets/training")[fit]
        * synthetic_view.array("inputs/capacity_mw")[fit]
    ).astype(np.float64)
    own = ~fitted.target.fallback
    assert fitted.scale is MwNodeZ and own.sum() >= 2
    np.testing.assert_allclose(
        fitted.target.mean[own], np.nanmean(mw, axis=0)[own], rtol=1e-5
    )
    np.testing.assert_allclose(
        fitted.target.std[own], np.nanstd(mw, axis=0)[own], rtol=1e-4
    )


def test_cf_target_statistics_are_the_training_target_scaler(tune_fit):
    training = tune_fit.stats.channels["targets/training"]

    assert tune_fit.scale is CfNodeZ
    np.testing.assert_array_equal(tune_fit.target.mean, training.mean)
    np.testing.assert_array_equal(tune_fit.target.std, training.std)


def test_a_late_node_takes_its_regions_capacity(synthetic_view, tune_fit):
    # NE_E starts at hour 1,000 of the 1,200 train hours: below 500 h of history.
    late = synthetic_view.node_ids.index("NE_E")
    region = synthetic_view.nodes["region"].to_numpy()
    capacity = synthetic_view.array("inputs/capacity_mw")[tune_fit.stats.fit]
    peers = (region == "Nordeste") & ~tune_fit.target.fallback

    assert tune_fit.target.fallback[late]
    assert tune_fit.capacity_mw[late] == pytest.approx(
        np.nanmean(capacity[:, peers]), rel=1e-5
    )
