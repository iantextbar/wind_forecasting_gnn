"""Fitted statistics (fit range only, regional fallback) and calendar keys."""

from __future__ import annotations

from dataclasses import fields, replace

import numpy as np
import pytest

from scripts.loader.calendar import encodings, local_hour, local_month
from scripts.loader.stats import fit_stats
from scripts.loader.view import GoldView


def assert_same_stats(a, b) -> None:
    for f in fields(a):
        left, right = getattr(a, f.name), getattr(b, f.name)
        if f.name == "channels":
            assert left.keys() == right.keys()
            for key in left:
                for g in fields(left[key]):
                    np.testing.assert_array_equal(
                        getattr(left[key], g.name), getattr(right[key], g.name)
                    )
        elif isinstance(left, np.ndarray):
            np.testing.assert_array_equal(left, right)
        else:
            assert left == right


def test_stats_read_only_the_fit_range(
    make_gold, synthetic_view, stats_config, tune_ranges
):
    fit = tune_ranges.fit
    rng = np.random.default_rng(1)

    def garbage_outside_fit(key, array):
        array = array.copy()
        outside = np.ones(len(array), dtype=bool)
        outside[fit] = False
        if array.dtype == bool:
            array[outside] = ~array[outside]
        else:
            noise = rng.normal(50, 100, array[outside].shape)
            noise[rng.random(noise.shape) < 0.3] = np.nan
            array[outside] = noise
        return array

    poisoned = GoldView(make_gold(transform=garbage_outside_fit))

    assert_same_stats(
        fit_stats(synthetic_view, fit, stats_config),
        fit_stats(poisoned, fit, stats_config),
    )


def test_stats_change_when_the_fit_range_does(
    synthetic_view, stats_config, tune_ranges
):
    a = fit_stats(synthetic_view, tune_ranges.fit, stats_config)
    b = fit_stats(synthetic_view, slice(0, 900), stats_config)

    assert not np.array_equal(
        a.channels["targets/training"].mean, b.channels["targets/training"].mean
    )


def test_regional_fallback_below_min_hours(synthetic_view, stats_config, tune_ranges):
    ids = list(synthetic_view.node_ids)
    late = ids.index("NE_E")
    stats = fit_stats(synthetic_view, tune_ranges.fit, stats_config)
    target = stats.channels["targets/training"]

    assert 0 < target.count[late] < stats_config.min_history_hours
    assert target.fallback.tolist() == [i == late for i in range(len(ids))]

    # The region's pooled mean over the nodes with enough history.
    regions = synthetic_view.nodes["region"].to_numpy()
    donors = (regions == "Nordeste") & ~target.fallback
    values = synthetic_view.array("targets/training")[tune_ranges.fit][:, donors]
    assert target.mean[late] == pytest.approx(np.nanmean(values), rel=1e-6)
    assert target.std[late] == pytest.approx(np.nanstd(values), rel=1e-5)
    np.testing.assert_array_equal(stats.fit_hours, target.count)

    # Its month-hour means are the donors' pooled ones too.
    time = synthetic_view.time[tune_ranges.fit]
    cell = (local_month(time) == 1) & (local_hour(time) == 5)
    assert stats.climatology[0, 5, late] == pytest.approx(
        np.nanmean(values[cell]), rel=1e-5
    )

    lowered = fit_stats(
        synthetic_view, tune_ranges.fit, replace(stats_config, min_history_hours=10)
    )
    own = lowered.channels["targets/training"]
    assert not own.fallback.any()
    assert own.mean[late] == pytest.approx(
        np.nanmean(synthetic_view.array("targets/training")[tune_ranges.fit][:, late]),
        rel=1e-6,
    )


def test_climatology_is_the_month_hour_mean(synthetic_view, stats_config, tune_ranges):
    fit = tune_ranges.fit
    stats = fit_stats(synthetic_view, fit, stats_config)
    target = synthetic_view.array("targets/training")[fit]
    hour, month = (
        local_hour(synthetic_view.time[fit]),
        local_month(synthetic_view.time[fit]),
    )
    node = synthetic_view.node_ids.index("NE_A")

    cell = (month == 1) & (hour == 5)
    expected = np.nanmean(target[cell, node])

    assert stats.climatology.shape == (12, 24, len(synthetic_view.node_ids))
    assert stats.climatology[0, 5, node] == pytest.approx(expected, rel=1e-5)
    assert np.isfinite(stats.climatology).all()


def test_prevailing_stand_in_from_fit_range_era5(
    synthetic_view, stats_config, tune_ranges
):
    stats = fit_stats(synthetic_view, tune_ranges.fit, stats_config)
    ids = list(synthetic_view.node_ids)
    sigel = synthetic_view.nodes["prevailing_from_deg"].to_numpy()

    assert [ids[i] for i in np.flatnonzero(stats.prevailing_fitted)] == ["NE_C", "S_C"]
    known = ~stats.prevailing_fitted
    np.testing.assert_allclose(stats.prevailing_from_deg[known], sigel[known])
    # The synthetic wind veers ±20° around 90° (Nordeste) and 180° (Sul).
    assert abs(stats.prevailing_from_deg[ids.index("NE_C")] - 90) < 20
    assert abs(stats.prevailing_from_deg[ids.index("S_C")] - 180) < 20


def test_label_0400_utc_is_local_hour_0():
    labels = np.array(
        [
            "2023-03-10T04:00",
            "2023-03-10T03:00",
            "2023-02-01T03:00",
            "2023-02-01T04:00",
        ],
        dtype="datetime64[s]",
    )

    np.testing.assert_array_equal(local_hour(labels), [0, 23, 23, 0])
    np.testing.assert_array_equal(local_month(labels), [3, 3, 1, 2])
    codes = encodings(labels)
    assert codes.shape == (4, 4) and codes.dtype == np.float32
    np.testing.assert_allclose(codes[0, :2], [0.0, 1.0], atol=1e-7)


def test_capacity_scales_relative_to_its_fit_mean(synthetic_view, stats_config):
    # NE_B holds 100 MW until hour 700, then 150 MW. Fitted before the step its
    # std is 0, so a z-score would put 50 / std_floor into the inputs.
    node = synthetic_view.node_ids.index("NE_B")
    stats = fit_stats(synthetic_view, slice(0, 700), stats_config)
    capacity = stats.channels["inputs/capacity_mw"]
    after = synthetic_view.array("inputs/capacity_mw")[800]

    scaled = capacity.normalize(after)

    assert capacity.relative and capacity.std[node] == stats_config.std_floor
    assert capacity.mean[node] == pytest.approx(100.0)
    assert scaled[node] == pytest.approx(0.5)
    assert np.abs(scaled[np.isfinite(scaled)]).max() < 1


def test_a_channel_is_scaled_one_way_only(synthetic_view, stats_config, tune_ranges):
    both = replace(stats_config, scaled=[*stats_config.scaled, "inputs/capacity_mw"])

    with pytest.raises(ValueError, match="both"):
        fit_stats(synthetic_view, tune_ranges.fit, both)
