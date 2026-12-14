"""Spatial-decay EDA: anomalies, ranks, pair geometry, kernel selection."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from scripts.eda import spatial_decay as sd
from scripts.eda.structure import lagged_correlations


def test_climatology_anomalies_remove_each_month_hour_mean_per_column():
    month = np.array([1, 1, 1, 1, 2, 2])
    hour = np.array([0, 0, 1, 1, 0, 0])
    x = np.array(
        [[1.0, 10.0], [3.0, np.nan], [5.0, 20.0], [7.0, 22.0], [0.0, 4.0], [2.0, 6.0]]
    )

    out = sd.climatology_anomalies(x, month, hour)

    np.testing.assert_allclose(out[:, 0], [-1, 1, -1, 1, -1, 1])
    # A NaN stays NaN and does not enter its cell's mean.
    assert np.isnan(out[1, 1]) and out[0, 1] == 0.0
    np.testing.assert_allclose(out[2:, 1], [-1, 1, -1, 1])


def test_rank_transform_keeps_order_and_nans():
    x = np.array([[3.0], [np.nan], [1.0], [2.0]])

    out = sd.rank_transform(x)[:, 0]

    np.testing.assert_allclose(out[[0, 2, 3]], [3 / 4, 1 / 4, 2 / 4])
    assert np.isnan(out[1])


def test_pair_geometry_splits_distance_on_the_wind_axis():
    # j's wind blows from the east (90°), so it blows toward the west. i lies east
    # of j (upwind, along the axis); k lies north of j (across the axis).
    nodes = pl.DataFrame(
        {
            "index": [0, 1, 2],
            sd.GROUP: ["i", "j", "k"],
            "latitude": [0.0, 0.0, 1.0],
            "longitude": [1.0, 0.0, 0.0],
            "prevailing_from_deg": [90.0, 90.0, 90.0],
        }
    )

    pairs = sd.pair_geometry(nodes)
    i_to_j = pairs.filter((pl.col("i") == 0) & (pl.col("j") == 1)).row(0, named=True)
    k_to_j = pairs.filter((pl.col("i") == 2) & (pl.col("j") == 1)).row(0, named=True)

    assert pairs.height == 6
    assert i_to_j["upwind"] and i_to_j["axis_angle_deg"] == pytest.approx(0, abs=1e-6)
    assert i_to_j["along_km"] == pytest.approx(i_to_j["distance_km"])
    assert k_to_j["axis_angle_deg"] == pytest.approx(90, abs=1e-6)
    assert k_to_j["across_km"] == pytest.approx(k_to_j["distance_km"])


def test_lagged_correlations_count_only_the_chosen_source_hours():
    rng = np.random.default_rng(0)
    a = rng.normal(size=400)
    # b copies a one hour later in the first half only, and is noise afterwards.
    b = np.concatenate([[0.0], a[:199], rng.normal(size=200)])
    x = np.column_stack([a, b])
    first_half = np.arange(400) < 198

    everywhere = lagged_correlations(x, 1)[2, 0, 1]
    chosen = lagged_correlations(x, 1, source_hours=first_half)[2, 0, 1]

    assert chosen == pytest.approx(1.0)
    assert everywhere < 0.8


def test_cross_validation_prefers_the_family_that_generated_the_data():
    rng = np.random.default_rng(1)
    n = 30
    lat, lon = rng.uniform(-8, -3, n), rng.uniform(-41, -35, n)
    i, j = (a.ravel() for a in np.meshgrid(np.arange(n), np.arange(n), indexing="ij"))
    keep = i != j
    i, j = i[keep], j[keep]
    d = np.hypot(lat[i] - lat[j], lon[i] - lon[j]) * 111.0
    y = 0.9 * np.exp(-d / 150.0) + rng.normal(scale=0.02, size=d.size)

    cv = sd.cross_validated_kernels(d, y, i, j, sd.node_folds(n, 5, seed=0))
    summary = sd.kernel_summary(cv)
    rmse = dict(zip(summary["kernel"], summary["rmse"], strict=True))

    assert rmse["exponential"] < rmse["gaussian"]
    assert rmse["exponential"] < rmse["linear"]
    # The exponential's fit recovers the length scale on every fold.
    lengths = [p[1] for p in cv.filter(pl.col("kernel") == "exponential")["params"]]
    assert all(abs(length - 150) < 15 for length in lengths)


def test_lagged_shifts_both_ways_with_nan_padding():
    x = np.array([1.0, 2.0, 3.0, 4.0])

    np.testing.assert_array_equal(sd.lagged(x, 1), [np.nan, 1, 2, 3])
    np.testing.assert_array_equal(sd.lagged(x, -2), [3, 4, np.nan, np.nan])


def test_circular_hour_difference_wraps_around_midnight():
    out = sd.circular_hour_difference(np.array([22, 3, 6]), np.array([2, 23, 18]))

    np.testing.assert_array_equal(out, [4, -4, 12])


def test_speed_terciles_split_hours_by_the_regional_mean():
    speed = np.array([[1.0, 3.0], [5.0, 7.0], [9.0, 11.0], [np.nan, np.nan]])

    np.testing.assert_array_equal(sd.speed_terciles(speed), [0, 1, 2, -1])


def test_diurnal_peak_hour_finds_each_columns_maximum():
    hour = np.tile(np.arange(24), 3)
    x = np.column_stack(
        [np.cos(2 * np.pi * (hour - 15) / 24), np.cos(2 * np.pi * (hour - 3) / 24)]
    )

    np.testing.assert_array_equal(sd.diurnal_peak_hour(x, hour), [15, 3])


def test_coast_distance_is_to_the_nearest_sea_cell():
    nodes = pl.DataFrame({"latitude": [0.0, 0.0], "longitude": [0.0, 1.0]})
    sea = pl.DataFrame({"latitude": [0.0, 0.0], "longitude": [2.0, 3.0]})

    out = sd.coast_distance_km(nodes, sea)

    np.testing.assert_allclose(out, [2 * 111.195, 111.195], rtol=1e-3)


def _gain_series(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """i is an AR(1) process; j copies i three hours later, plus noise; k is
    unrelated to both."""
    rng = np.random.default_rng(seed)
    t = 6000
    i = np.zeros(t)
    for s in range(1, t):
        i[s] = 0.7 * i[s - 1] + rng.normal()
    j = np.concatenate([np.zeros(3), i[:-3]]) + rng.normal(scale=0.5, size=t)
    k = rng.normal(size=t)
    return np.column_stack([i, j, k]), np.arange(t) % 24


def test_pair_gain_finds_an_upstream_source_and_not_an_unrelated_one():
    x, hour = _gain_series(0)
    setup = sd.GainSetup(own_lags=(0, 1), cross_lags=(0, 1, 2), split=0.6, seed=0)

    upstream = sd.pair_gain(x, 0, 1, horizon=2, hour=hour, setup=setup)
    unrelated = sd.pair_gain(x, 2, 1, horizon=2, hour=hour, setup=setup)

    # j at t + 2 is i at t − 1: known at the origin, so i's past helps a lot.
    assert upstream["gain_linear"] > 0.2 and upstream["gain_boost"] > 0.2
    assert abs(unrelated["gain_linear"]) < 0.01
    assert abs(unrelated["gain_boost"]) < 0.02


def test_pair_gain_cannot_use_the_source_after_the_origin():
    # j copies i three hours later. At horizon 5, j(t + 5) is i(t + 2): after the
    # origin. Cross lags are ≥ 0, so i's future never enters and i can add only
    # what its own memory carries to t + 2.
    x, hour = _gain_series(1)
    setup = sd.GainSetup(own_lags=(0,), cross_lags=(0,), split=0.6, seed=0)
    near = sd.pair_gain(x, 0, 1, horizon=2, hour=hour, setup=setup)
    far = sd.pair_gain(x, 0, 1, horizon=5, hour=hour, setup=setup)

    # With i's value at t, j(t + 2) = i(t − 1) is partly known; j(t + 5) = i(t + 2)
    # only through i's AR(1) memory (0.7³ of it), so the gain must fall.
    assert far["gain_linear"] < near["gain_linear"]


def test_stratified_pairs_take_the_same_number_from_each_stratum():
    pairs = pl.DataFrame(
        {
            "i": list(range(12)),
            "j": [99] * 12,
            "distance_km": [10.0, 20, 30, 40, 60, 70, 80, 90, 15, 25, 65, 75],
            "axis_angle_deg": [5.0] * 8 + [80.0] * 4,
            "upwind": [True, True, False, False] * 2 + [True] * 4,
        }
    )

    out = sd.stratified_pairs(pairs, bins_km=[0, 50, 100], per_stratum=1, seed=0)

    assert out.height == 6  # 2 bins × 3 classes
    assert out.group_by("distance_bin", "direction").len()["len"].max() == 1


def test_lag_regression_separates_transport_from_the_daily_cycle():
    rng = np.random.default_rng(0)
    n = 400
    along = rng.uniform(50, 400, n)
    upwind = rng.random(n) < 0.5
    phase = rng.integers(-6, 7, n).astype(float)
    signed = np.where(upwind, along, -along)
    pairs = pl.DataFrame(
        {
            "along_km": along,
            "upwind": upwind,
            "d_phase": phase,
            "lag": 1.2 * signed / 100 + 0.5 * phase,
        }
    )

    out = sd.lag_regression(pairs, "lag")

    assert out["pairs"] == n
    assert out["h_per_100km"] == pytest.approx(1.2)
    assert out["h_per_peak_hour"] == pytest.approx(0.5)


def test_reversed_pairs_swap_source_and_target():
    pairs = pl.DataFrame(
        {"i": [0, 1, 0, 2], "j": [1, 0, 2, 0], "axis_angle_deg": [1.0, 2, 3, 4]}
    )

    out = sd.reversed_pairs(pairs.head(1), pairs)

    assert out.select("i", "j", "axis_angle_deg").rows() == [(1, 0, 2.0)]


def test_drop_inactive_renumbers_the_groups_with_values():
    nodes = pl.DataFrame({"stable_group": ["a", "b", "c"]})
    cf = np.array([[1.0, np.nan, 2.0], [np.nan, np.nan, 3.0]])

    kept, matrices = sd.drop_inactive(nodes, {"cf": cf, "u": cf * 2})

    assert kept.rows() == [(0, "a"), (1, "c")]
    np.testing.assert_array_equal(matrices["u"], [[2.0, 4.0], [np.nan, 6.0]])


def test_regime_kernel_fits_keeps_other_regimes_when_one_cannot_be_fitted():
    x = np.random.default_rng(0).standard_normal((100, 4))
    pairs = pl.DataFrame(
        {"i": [0, 0, 0, 1], "j": [1, 2, 3, 2], "distance_km": [50.0, 100, 200, 400]}
    )
    regime = np.zeros(100, dtype=int)  # no hour has the "strong" code

    fits = sd.regime_kernel_fits(pairs, {"cf": x}, regime, {"strong": 2, "weak": 0})

    rows = {r["regime"]: r for r in fits.iter_rows(named=True)}
    assert rows["strong"]["length_km"] is None
    assert rows["weak"]["length_km"] is not None
