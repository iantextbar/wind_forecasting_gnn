"""Feature and target transforms: scaling, lag, carried capacity, round trips."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
import torch

from scripts.loader.stats import ChannelStats
from scripts.loader.transforms import (
    CfNodeZ,
    MwNodeZ,
    capacity_known,
    lagged,
    scale_input,
    target_scale,
)

ROUND_TRIP_TOLERANCE = 1e-6


def _stats(mean, std) -> ChannelStats:
    n = len(mean)
    return ChannelStats(
        mean=np.asarray(mean, np.float32),
        std=np.asarray(std, np.float32),
        count=np.zeros(n, np.int64),
        fallback=np.zeros(n, bool),
    )


def test_scale_input_z_scores_then_fills_missing_with_zero():
    values = np.array([[1.0, np.nan], [3.0, 10.0]], np.float32)

    scaled = scale_input(values, _stats([2.0, 4.0], [1.0, 2.0]))
    raw = scale_input(values, None)

    np.testing.assert_array_equal(scaled, [[-1.0, 0.0], [1.0, 3.0]])
    np.testing.assert_array_equal(raw, [[1.0, 0.0], [3.0, 10.0]])
    assert scaled.dtype == np.float32


def test_lagged_reads_k_hours_back():
    values = np.arange(10, dtype=np.float32).reshape(5, 2)

    shifted = lagged(values, 2)

    assert np.isnan(shifted[:2]).all()
    np.testing.assert_array_equal(shifted[2:], values[:3])
    assert lagged(values, 0) is values
    with pytest.raises(ValueError, match="future"):
        lagged(values, -1)


def test_capacity_is_carried_forward_never_back():
    capacity = np.array(
        [[np.nan, 10.0], [5.0, np.nan], [np.nan, np.nan], [7.0, 12.0]], np.float32
    )

    known = capacity_known(capacity, fallback=np.array([99.0, 98.0]))

    np.testing.assert_array_equal(
        known, [[99.0, 10.0], [5.0, 10.0], [5.0, 10.0], [7.0, 12.0]]
    )


@pytest.mark.parametrize("scale_class", [CfNodeZ, MwNodeZ])
@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_target_round_trip(scale_class, backend):
    rng = np.random.default_rng(0)
    b, h, n = 4, 6, 5
    cf = rng.uniform(0, 1, (b, h, n)).astype(np.float32)
    capacity = rng.uniform(20, 400, (b, n)).astype(np.float32)
    series = scale_class.series(cf[:, 0], capacity)
    mean, std = series.mean(0), series.std(0) + 1e-3
    if backend == "torch":
        cf, capacity, mean, std = map(torch.as_tensor, (cf, capacity, mean, std))
    scale = scale_class(mean=mean, std=std)

    back = scale.to_cf(scale.to_model(cf, capacity), capacity)

    np.testing.assert_allclose(
        np.asarray(back), np.asarray(cf), rtol=0, atol=ROUND_TRIP_TOLERANCE
    )


def test_mw_scale_converts_back_with_the_capacity_given():
    scale = MwNodeZ(mean=np.array([50.0]), std=np.array([25.0]))
    value = np.array([[[1.0]]])  # 75 MW

    assert scale.to_cf(value, np.array([[150.0]]))[0, 0, 0] == pytest.approx(0.5)
    assert scale.to_cf(value, np.array([[300.0]]))[0, 0, 0] == pytest.approx(0.25)


def test_unknown_target_scale_is_refused():
    assert target_scale("cf_node_z") is CfNodeZ
    assert target_scale("mw_node_z") is MwNodeZ
    with pytest.raises(ValueError, match="cf_node_z"):
        target_scale("mw")


def test_fitting_and_transforms_import_without_torch():
    # torch set to None in sys.modules makes any `import torch` raise.
    code = (
        "import sys; sys.modules['torch'] = None\n"
        "import scripts.loader.fit, scripts.loader.transforms\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )

    assert result.returncode == 0, result.stderr


def test_scale_input_scales_a_relative_channel_by_its_mean():
    # Capacity: constant in the fit range (std 0), 50% higher afterwards.
    stats = ChannelStats(
        mean=np.array([100.0], np.float32),
        std=np.array([1e-3], np.float32),
        count=np.zeros(1, np.int64),
        fallback=np.zeros(1, bool),
        relative=True,
    )

    scaled = scale_input(np.array([[100.0], [150.0], [np.nan]]), stats)

    np.testing.assert_allclose(scaled[:, 0], [0.0, 0.5, 0.0], atol=1e-6)
