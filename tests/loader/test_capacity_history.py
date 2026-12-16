"""Capacity history (D-039): causal, defined from each node's first capacity on, and
shaped like the ramp-up it is there to explain."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from scripts.loader.ranges import origins
from scripts.loader.transforms import (
    SETTLED_HALF_LIVES,
    capacity_history,
    capacity_history_names,
)

HALF_LIFE = 48


def _step(hours=600, at=300, before=100.0, after=150.0):
    capacity = np.full((hours, 1), before)
    capacity[at:] = after
    return capacity


def test_a_steady_node_reads_zero():
    history = capacity_history(np.full((400, 2), 80.0), [HALF_LIFE])

    np.testing.assert_allclose(history[..., 0], 0.0, atol=1e-6)


def test_a_step_jumps_then_fades_with_the_half_life():
    history = capacity_history(_step(), [HALF_LIFE])[:, 0, 0]
    jump = history[300]

    assert history[299] == pytest.approx(0.0, abs=1e-6)
    # The step's own hour enters the average: EMA = 100 + α · 50.
    alpha = 1 - 0.5 ** (1 / HALF_LIFE)
    assert jump == pytest.approx(150 / (100 + 50 * alpha) - 1, rel=1e-4)
    # The average closes half of the gap in one half-life: capacity / EMA − 1 falls
    # from 0.5 to 150 / 125 − 1.
    assert history[300 + HALF_LIFE - 1] == pytest.approx(150 / 125 - 1, rel=2e-2)
    assert (np.diff(history[300:]) < 0).all()
    assert history[-1] < 0.02


def test_the_longer_half_life_remembers_the_step_longer():
    short, long, _ = capacity_history(_step(), [24, 240])[:, 0].T

    assert long[450] > short[450] > 0
    assert short[301] > 0


def test_history_never_reads_later_capacity():
    # Truncation: whatever happens after hour t leaves row t unchanged.
    rng = np.random.default_rng(0)
    capacity = 50 + 50 * rng.random((500, 3))
    capacity[rng.random(capacity.shape) < 0.1] = np.nan
    cut = 250
    changed = capacity.copy()
    changed[cut + 1 :] = 1e6 * rng.random((499 - cut, 3))

    a = capacity_history(capacity, [24, 120])
    b = capacity_history(changed, [24, 120])

    np.testing.assert_array_equal(a[: cut + 1], b[: cut + 1])


def test_a_late_node_has_no_history_until_it_publishes():
    capacity = np.full((300, 2), 100.0)
    capacity[:200, 1] = np.nan
    capacity[250:, 1] = 200.0

    history = capacity_history(capacity, [HALF_LIFE])

    # Zero change and zero history before the first capacity: no origin is lost.
    assert (history[:200, 1] == 0).all() and np.isfinite(history).all()
    assert history[200, 1, 1] == 0  # first hour: no history yet
    assert history[201, 1, 1] > 0
    assert history[250, 1, 0] > 0  # a step 50 hours after it started is seen
    # The other node started at hour 0 and is unaffected by it.
    np.testing.assert_allclose(history[:, 0, 0], 0.0, atol=1e-9)


def test_history_length_saturates_after_settled_half_lives():
    first = 100
    capacity = np.full((900, 1), 10.0)
    capacity[:first] = np.nan

    history = capacity_history(capacity, [24, 48])
    length = history[first:, 0, -1]
    settled = SETTLED_HALF_LIVES * 48

    assert length[0] == 0
    assert length[settled // 2] == pytest.approx(0.5)
    assert (length[settled:] == 1).all()


def test_a_gap_in_capacity_carries_the_last_value_forward():
    capacity = np.full((200, 1), 100.0)
    capacity[100:120] = np.nan

    history = capacity_history(capacity, [HALF_LIFE])

    assert np.isfinite(history).all()
    np.testing.assert_allclose(history[..., 0], 0.0, atol=1e-6)


def test_no_half_lives_means_no_channels():
    assert capacity_history_names([]) == ()
    assert capacity_history(np.ones((10, 2)), []).shape == (10, 2, 0)
    with pytest.raises(ValueError, match="half-lives"):
        capacity_history(np.ones((10, 2)), [0])


def test_the_batch_carries_the_history_at_the_origin(
    tune_source, tune_ranges, synthetic_view
):
    # NE_B steps from 90 to 150 MW at hour 700 (synthetic gold).
    node = synthetic_view.node_ids.index("NE_B")
    names = tune_source.feature_names
    short = names.index(capacity_history_names([48, 120])[0])
    starts = origins(
        synthetic_view,
        tune_ranges.fit,
        tune_source.dims.lookback,
        tune_source.dims.horizon,
        require_target=False,
    )
    origin = np.array([700, 701, 760])

    batch = next(tune_source.batches(origin, 8, shuffle=False, generator=None))

    last = batch.x[:, -1, node, short]
    assert 700 in starts
    assert last[0] > 0.2 and torch.isfinite(batch.x).all()
    assert last[2] < last[0]  # sixty hours on, the average has caught up
    # Nothing in the window before the step sees it.
    before = next(
        tune_source.batches(np.array([699]), 1, shuffle=False, generator=None)
    )
    assert before.x[0, :, node, short].abs().max() < 1e-6
