"""GoldView, run ranges and forecast origins."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.loader.ranges import TestSetLocked, origins, run_ranges
from scripts.loader.transforms import CfNodeZ
from scripts.loader.view import GoldView

LOOKBACK, HORIZON = 24, 12


def test_view_selects_nodes_in_gold_order(synthetic_store):
    view = GoldView(synthetic_store, ["S_B", "NE_A"])
    columns = [
        synthetic_store.nodes["stable_group"].to_list().index(n) for n in view.node_ids
    ]

    assert view.node_ids == ("NE_A", "S_B")
    np.testing.assert_array_equal(
        view.array("targets/training"),
        synthetic_store.array("targets/training")[:, columns],
    )
    np.testing.assert_array_equal(
        view.array("static/distance_km"),
        synthetic_store.array("static/distance_km")[np.ix_(columns, columns)],
    )
    assert view.nodes["stable_group"].to_list() == ["NE_A", "S_B"]
    assert len(view.time) == len(synthetic_store.time)
    assert not view.array("targets/training").flags.writeable


@pytest.mark.parametrize("nodes", [["NE_A", "NE_A"], ["XX"], []])
def test_view_refuses_bad_node_lists(synthetic_store, nodes):
    with pytest.raises(ValueError):
        GoldView(synthetic_store, nodes)


def test_tune_and_dev_fit_train_and_score_validation(synthetic_view):
    train, validation = (
        synthetic_view.split("train"),
        synthetic_view.split("validation"),
    )

    tune = run_ranges(synthetic_view, "tune")
    dev = run_ranges(synthetic_view, "dev", fit_last_hours=300)

    assert (tune.fit, tune.select, tune.evaluate) == (train, validation, validation)
    assert dev.fit == slice(train.stop - 300, train.stop)
    assert (dev.select, dev.evaluate) == (validation, validation)


def test_refit_merges_train_and_validation(synthetic_view):
    final = run_ranges(synthetic_view, "final", allow_test=True)

    assert final.fit == slice(
        synthetic_view.split("train").start, synthetic_view.split("validation").stop
    )
    assert final.select is None
    assert final.evaluate == synthetic_view.split("test")


@pytest.mark.parametrize(
    ("mode", "allow_test"), [("final", False), ("tune", True), ("dev", True)]
)
def test_test_range_needs_final_and_allow_test(synthetic_view, mode, allow_test):
    with pytest.raises(TestSetLocked):
        run_ranges(synthetic_view, mode, allow_test=allow_test)


def test_no_mode_reaches_test_without_the_flag(synthetic_view):
    test = synthetic_view.split("test")
    for mode in ("dev", "tune"):
        ranges = run_ranges(synthetic_view, mode)
        for part in (ranges.fit, ranges.select, ranges.evaluate):
            assert part.stop <= test.start


def test_boundary_rule(synthetic_view):
    train = synthetic_view.split("train")

    found = origins(synthetic_view, train, LOOKBACK, HORIZON, require_target=False)

    # Inputs from gold's first hour; the last origin's targets end on the last
    # train hour, and the next origin's would cross into validation.
    assert found[0] == LOOKBACK - 1
    assert found[-1] == train.stop - 1 - HORIZON
    assert (found + HORIZON < train.stop).all()
    validation = synthetic_view.split("validation")
    later = origins(synthetic_view, validation, LOOKBACK, HORIZON, require_target=False)
    assert later[0] == validation.start
    assert later[-1] + HORIZON == validation.stop - 1


def test_evaluation_keeps_every_origin(synthetic_view):
    validation = synthetic_view.split("validation")

    found = origins(synthetic_view, validation, LOOKBACK, HORIZON, require_target=False)

    np.testing.assert_array_equal(
        found, np.arange(validation.start, validation.stop - HORIZON)
    )
    assert found.dtype == np.int64


def test_training_origins_have_a_finite_target(make_gold):
    # No target at all on hours 300..399: origins whose whole horizon falls
    # inside are dropped, and only those.
    blank = slice(300, 400)

    def blank_targets(key, array):
        if key == "targets/training":
            array = array.copy()
            array[blank] = np.nan
        return array

    view = GoldView(make_gold(transform=blank_targets))
    train = view.split("train")
    every = origins(view, train, LOOKBACK, HORIZON, require_target=False)

    scale = CfNodeZ(mean=np.zeros(1), std=np.ones(1))
    kept = origins(view, train, LOOKBACK, HORIZON, require_target=True, scale=scale)

    targets = view.array("targets/training")
    finite = np.array(
        [np.isfinite(targets[t + 1 : t + 1 + HORIZON]).any() for t in every]
    )
    np.testing.assert_array_equal(kept, every[finite])
    dropped = set(every) - set(kept)
    assert dropped == set(range(blank.start - 1, blank.stop - HORIZON))
