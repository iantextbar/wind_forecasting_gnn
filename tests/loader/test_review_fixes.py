"""Regression tests for the findings of the post-merge review of PR #16."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from scripts.loader.device import to_device
from scripts.loader.fit import fit_loader
from scripts.loader.ranges import origins
from scripts.loader.transforms import MwNodeZ, capacity_history
from scripts.loader.view import GoldView


def _batch(source, origin: int):
    return next(source.batches(np.array([origin]), 1, shuffle=False, generator=None))


# --- only input channels reach x, only the training target reaches y -------------


@pytest.mark.parametrize(
    "key", ["weather/u100", "targets/measured", "targets/training"]
)
def test_a_key_that_is_not_an_input_is_refused(
    synthetic_view, tune_fit, data_config, key
):
    cfg = replace(data_config, inputs=[*data_config.inputs, key])

    with pytest.raises(ValueError, match="only inputs/"):
        to_device(synthetic_view, tune_fit, cfg)


def _with_target(cfg, key):
    stats = replace(cfg.stats, target=key)
    return replace(cfg, stats=stats)


def test_fitting_on_another_target_is_refused_before_it_is_read(spy_view, data_config):
    cfg = _with_target(data_config, "targets/measured")

    with pytest.raises(ValueError, match="targets/training"):
        fit_loader(spy_view, spy_view.split("train"), cfg)
    assert "targets/measured" not in spy_view.read


def test_batching_another_target_is_refused_before_it_is_read(
    spy_view, tune_fit, data_config
):
    cfg = _with_target(data_config, "targets/measured")

    with pytest.raises(ValueError, match="targets/training"):
        to_device(spy_view, tune_fit, cfg)
    assert "targets/measured" not in spy_view.read


# --- MW statistics of a short-history node ---------------------------------------


def test_a_short_history_node_borrows_its_statistics_in_capacity_factor(
    synthetic_view, tune_ranges, data_config
):
    fit = tune_ranges.fit
    mw = fit_loader(synthetic_view, fit, replace(data_config, target_scale="mw_node_z"))
    cf = fit_loader(synthetic_view, fit, data_config)
    late = synthetic_view.node_ids.index("NE_E")

    assert mw.target.fallback[late]
    assert mw.target.mean[late] == cf.target.mean[late]
    assert mw.target.std[late] == cf.target.std[late]


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_a_neutral_mw_forecast_of_a_short_history_node_ignores_its_size(backend):
    mean = np.array([0.4, 0.4, 80.0], np.float32)
    std = np.array([0.2, 0.2, 30.0], np.float32)
    fallback = np.array([True, True, False])
    capacity = np.array([[112.5, 549.0, 200.0]], np.float32)
    neutral = np.zeros((1, 2, 3), np.float32)
    if backend == "torch":
        mean, std, fallback, capacity, neutral = map(
            torch.as_tensor, (mean, std, fallback, capacity, neutral)
        )
    scale = MwNodeZ(mean=mean, std=std, fallback=fallback)

    cf = np.asarray(scale.to_cf(neutral, capacity))

    np.testing.assert_allclose(cf, [[[0.4, 0.4, 0.4]] * 2], rtol=1e-6)


# --- MW targets at origins before the node's first capacity ----------------------

FIRST_CAPACITY = 300


def _capacity_from(hour: int, column: int):
    def transform(key: str, array: np.ndarray) -> np.ndarray:
        if key != "inputs/capacity_mw":
            return array
        array = array.copy()
        array[:hour, column] = np.nan
        return array

    return transform


@pytest.fixture
def late_capacity_view(make_gold, synthetic_view) -> GoldView:
    """Synthetic gold where NE_D, which has a long history, publishes its first
    capacity at hour ``FIRST_CAPACITY``; its targets before that stay finite."""
    column = synthetic_view.node_ids.index("NE_D")
    return GoldView(make_gold(transform=_capacity_from(FIRST_CAPACITY, column)))


def test_mw_targets_are_masked_until_the_capacity_is_known(
    late_capacity_view, make_source
):
    source = make_source(late_capacity_view, target_scale="mw_node_z")
    node = late_capacity_view.node_ids.index("NE_D")
    others = [n for n in range(source.dims.nodes) if n != node]

    before = _batch(source, FIRST_CAPACITY - 1)
    at = _batch(source, FIRST_CAPACITY)

    assert not before.y_mask[..., node].any()
    assert (before.y[..., node] == 0).all()
    assert at.y_mask[..., node].any()
    targets = slice(FIRST_CAPACITY, FIRST_CAPACITY + source.dims.horizon)
    finite = np.isfinite(late_capacity_view.array("targets/training")[targets])
    np.testing.assert_array_equal(before.y_mask[0][:, others], finite[:, others])


def test_cf_targets_do_not_depend_on_a_known_capacity(late_capacity_view, make_source):
    source = make_source(late_capacity_view)
    node = late_capacity_view.node_ids.index("NE_D")
    origin = FIRST_CAPACITY - source.dims.horizon
    targets = slice(origin + 1, origin + 1 + source.dims.horizon)
    finite = np.isfinite(late_capacity_view.array("targets/training")[targets, node])

    batch = _batch(source, origin)

    assert finite.any()
    np.testing.assert_array_equal(batch.y_mask[0, :, node], finite)


def test_a_short_history_node_keeps_its_mw_targets(synthetic_view, make_source):
    # Its statistics are in capacity factor, so the assumed capacity cancels out.
    source = make_source(synthetic_view, target_scale="mw_node_z")
    node = synthetic_view.node_ids.index("NE_E")
    cf = synthetic_view.array("targets/training")[:, node]
    first = int(np.argmax(np.isfinite(cf)))

    batch = _batch(source, first - 1)

    np.testing.assert_array_equal(
        batch.y_mask[0, :, node], np.isfinite(cf[first : first + source.dims.horizon])
    )


# --- history length of groups older than gold ------------------------------------


def test_a_node_publishing_at_golds_start_is_settled():
    capacity = np.full((600, 3), 100.0)
    capacity[:5, 1] = np.nan  # a gap over gold's first hours
    capacity[:100, 2] = np.nan  # a new node

    length = capacity_history(capacity, [48])[..., -1]

    assert (length[:, 0] == 1).all()
    assert (length[:5, 1] == 0).all() and (length[5:, 1] == 1).all()
    assert (length[:101, 2] == 0).all() and 0 < length[150, 2] < 1


# --- a capacity dip is not new capacity ------------------------------------------

DIP_HOURS = 72


def _history(capacity: np.ndarray) -> np.ndarray:
    return capacity_history(capacity[:, None], [48], dip_hours=DIP_HOURS)[:, 0, 0]


@pytest.mark.parametrize("duration", [1, DIP_HOURS])
def test_a_dip_and_its_recovery_read_as_no_change(duration):
    capacity = np.full(600, 100.0)
    capacity[300 : 300 + duration] = 75.0

    np.testing.assert_allclose(_history(capacity), 0.0, atol=1e-6)


def test_a_drop_that_lasts_is_seen_after_the_window():
    capacity = np.full(600, 100.0)
    capacity[300:] = 75.0

    history = _history(capacity)

    np.testing.assert_allclose(history[: 300 + DIP_HOURS], 0.0, atol=1e-6)
    assert history[300 + DIP_HOURS] < -0.2


def test_capacity_above_the_previous_level_is_seen_at_once():
    capacity = np.full(600, 100.0)
    capacity[290:300] = 75.0
    capacity[300:] = 150.0

    assert _history(capacity)[300] > 0.4


def test_the_dip_window_reads_no_later_capacity():
    rng = np.random.default_rng(0)
    capacity = 50 + 50 * rng.random((500, 3))
    capacity[rng.random(capacity.shape) < 0.1] = np.nan
    changed = capacity.copy()
    changed[251:] = 1e6 * rng.random((249, 3))

    a = capacity_history(capacity, [24], dip_hours=DIP_HOURS)
    b = capacity_history(changed, [24], dip_hours=DIP_HOURS)

    np.testing.assert_array_equal(a[:251], b[:251])


# --- no origins, no batches ------------------------------------------------------


@pytest.mark.parametrize("shuffle", [False, True])
def test_empty_origins_yield_no_batch(tune_source, shuffle):
    empty = np.array([], dtype=np.int64)

    assert list(tune_source.batches(empty, 8, shuffle=shuffle, generator=None)) == []


# --- a temporary rise is not held (review of PR #17) ------------------------------


@pytest.mark.parametrize("duration", [1, DIP_HOURS])
def test_a_rise_that_ends_leaves_nothing_behind(duration):
    capacity = np.full(600, 100.0)
    capacity[300 : 300 + duration] = 130.0

    history = _history(capacity)

    assert history[300] > 0.25  # seen at once, while it lasts
    np.testing.assert_allclose(history[300 + duration :], 0.0, atol=1e-6)


def test_a_drop_after_a_spike_reads_like_a_drop_without_one():
    steady = np.full(600, 100.0)
    steady[324:] = 50.0
    spiked = steady.copy()
    spiked[300:324] = 104.0

    np.testing.assert_allclose(
        _history(spiked)[324:], _history(steady)[324:], atol=1e-6
    )


def test_a_rise_that_lasts_is_held_through_a_later_dip():
    capacity = np.full(900, 100.0)
    capacity[300:] = 150.0
    capacity[600:620] = 100.0

    history = _history(capacity)

    assert (history[600:620] > 0).all()


def test_two_dips_close_together_are_both_bridged():
    capacity = np.full(800, 100.0)
    capacity[300 : 300 + DIP_HOURS] = 75.0
    second = 300 + DIP_HOURS + 5
    capacity[second : second + DIP_HOURS] = 75.0

    np.testing.assert_allclose(_history(capacity), 0.0, atol=1e-6)


@pytest.mark.parametrize(("over", "seen"), [(0, False), (1, True)])
def test_dip_hours_is_the_longest_dip_that_is_bridged(over, seen):
    capacity = np.full(600, 100.0)
    capacity[300 : 300 + DIP_HOURS + over] = 75.0

    assert bool((_history(capacity) < -0.01).any()) is seen


# --- the score target is not fitted on through the stats lists --------------------


@pytest.mark.parametrize("field", ["scaled", "relative"])
def test_fitting_statistics_of_the_score_target_is_refused(
    spy_view, data_config, field
):
    keys = [*getattr(data_config.stats, field), "targets/measured"]
    cfg = replace(data_config, stats=replace(data_config.stats, **{field: keys}))

    with pytest.raises(ValueError, match="targets/measured"):
        fit_loader(spy_view, spy_view.split("train"), cfg)
    assert "targets/measured" not in spy_view.read


# --- training origins have a target in the run's scale ---------------------------


@pytest.fixture
def one_late_node(make_gold, synthetic_view) -> GoldView:
    column = synthetic_view.node_ids.index("NE_D")
    store = make_gold(transform=_capacity_from(FIRST_CAPACITY, column))
    return GoldView(store, ["NE_D"])


@pytest.mark.parametrize("scale", ["cf_node_z", "mw_node_z"])
def test_every_training_origin_has_a_usable_target(
    one_late_node, data_config, make_source, scale
):
    cfg = replace(data_config, target_scale=scale)
    fitted = fit_loader(one_late_node, one_late_node.split("train"), cfg)
    source = make_source(one_late_node, fitted, target_scale=scale)
    part = one_late_node.split("train")
    window = (cfg.lookback, cfg.horizon)

    kept = origins(
        one_late_node, part, *window, require_target=True, scale=fitted.target_scale()
    )

    every = origins(one_late_node, part, *window, require_target=False)
    usable = [bool(_batch(source, t).y_mask.any()) for t in every]
    np.testing.assert_array_equal(kept, every[usable])


def test_training_origins_need_the_target_scale(synthetic_view):
    with pytest.raises(ValueError, match="scale"):
        origins(
            synthetic_view, synthetic_view.split("train"), 24, 6, require_target=True
        )


def test_the_targets_a_scale_masks_are_logged(one_late_node, data_config, caplog):
    cfg = replace(data_config, target_scale="mw_node_z")
    fitted = fit_loader(one_late_node, one_late_node.split("train"), cfg)

    with caplog.at_level("INFO", logger="scripts.loader.ranges"):
        origins(
            one_late_node,
            one_late_node.split("train"),
            cfg.lookback,
            cfg.horizon,
            require_target=True,
            scale=fitted.target_scale(),
        )

    assert "mw_node_z" in caplog.text
    assert "masked for lack of a published capacity" in caplog.text
    assert " 0 (origin, node) pairs" not in caplog.text
