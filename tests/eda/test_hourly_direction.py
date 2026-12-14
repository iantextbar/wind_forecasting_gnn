"""Hourly-direction EDA: wind classes, class-split correlations and gains, fits."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from scripts.eda import hourly_direction as hd


def test_wind_to_deg_points_where_the_air_goes():
    # u > 0 is eastward: a westerly wind blows toward the east (90°).
    u = np.array([1.0, 0.0, -1.0, 0.0, 0.0])
    v = np.array([0.0, 1.0, 0.0, -1.0, 0.0])

    out = hd.wind_to_deg(u, v)

    np.testing.assert_allclose(out[:4], [90, 0, 270, 180])
    assert np.isnan(out[4])


def test_alignment_class_splits_at_45_degrees():
    # Wind toward the east; bearings east (aligned), north-east at 44° and 46°
    # off, north (cross) and west (away).
    u, v = np.array([1.0]), np.array([0.0])
    codes = [
        hd.alignment_class(hd.alignment_cos(u, v, b))[0]
        for b in (90.0, 90.0 - 44, 90.0 - 46, 0.0, 270.0)
    ]

    assert codes == [0, 0, 1, 1, 2]
    assert hd.alignment_class(np.array([np.nan]))[0] == -1


def test_disagreement_class_compares_directions_from():
    # SIGEL says the wind comes from the east (90°). A wind blowing toward the
    # west comes from the east: agreement. One toward the east is reversed.
    u = np.array([-1.0, -1.0, 0.0, 1.0, np.nan])
    v = np.array([0.0, -0.9, 1.0, 0.0, 0.0])

    out = hd.disagreement_class(u, v, 90.0)

    # 0°, about 42°, 90° (boundary: right-closed, so 45–90°), 180°, missing.
    np.testing.assert_array_equal(out, [0, 0, 1, 2, -1])
    assert hd.disagreement_class(u, v, np.nan)[0] == -1


def test_with_bearing_and_source_classes_follow_the_source_wind():
    nodes = pl.DataFrame(
        {
            "index": [0, 1],
            "latitude": [0.0, 0.0],
            "longitude": [0.0, 1.0],
            "prevailing_from_deg": [270.0, 270.0],
        }
    )
    pairs = hd.with_bearing(pl.DataFrame({"i": [0, 1], "j": [1, 0]}), nodes)
    # Group 0's wind blows east (toward group 1); group 1's blows north.
    u = np.array([[1.0, 0.0]])
    v = np.array([[0.0, 1.0]])

    classes = hd.source_alignment_classes(u, v, pairs)

    assert pairs["bearing_deg"].to_list() == pytest.approx([90.0, 270.0], abs=0.01)
    assert pairs["prevailing_from_deg_j"].to_list() == [270.0, 270.0]
    np.testing.assert_array_equal(classes, [[0, 1]])


def test_pair_classes_use_the_mean_of_both_groups_wind():
    pairs = pl.DataFrame(
        {"i": [0], "j": [1], "bearing_deg": [90.0], "prevailing_from_deg_j": [270.0]}
    )
    # Mean wind blows east, i.e. from the west, as SIGEL says; next hour, west.
    u = np.array([[2.0, 0.0], [-1.0, -1.0]])
    v = np.array([[0.0, 0.0], [0.0, 0.0]])

    np.testing.assert_array_equal(hd.pair_wind_classes(u, v, pairs)[:, 0], [0, 2])
    np.testing.assert_array_equal(
        hd.pair_disagreement_classes(u, v, pairs)[:, 0], [0, 2]
    )


def test_class_lagged_correlation_reads_the_class_at_the_source_hour():
    # j copies i two hours later in class-0 hours and copies -i in class-1 hours,
    # the class being that of i's hour.
    rng = np.random.default_rng(0)
    t = 4000
    xi = rng.standard_normal(t)
    classes = (np.arange(t) // 50 % 2).astype(np.int8)
    xj = np.full(t, np.nan)
    xj[2:] = np.where(classes[:-2] == 0, xi[:-2], -xi[:-2])

    corr, hours = hd.class_lagged_correlation(xi, xj, classes, 2, 4, min_count=10)

    assert corr[0, 4 + 2] == pytest.approx(1.0)
    assert corr[1, 4 + 2] == pytest.approx(-1.0)
    assert abs(corr[0, 4]) < 0.1
    # j's first two hours have no value, so they leave lag 0.
    assert hours.sum() == t - 2


def test_class_lagged_correlation_needs_min_hours():
    xi = np.arange(10.0)
    corr, hours = hd.class_lagged_correlation(
        xi, xi, np.zeros(10, dtype=np.int8), 2, 1, min_count=5
    )

    assert corr[0, 1] == pytest.approx(1.0)
    assert np.isnan(corr[1]).all() and hours[1] == 0


def test_refined_peak_places_a_symmetric_peak_between_hours():
    # Parabola with its vertex at +0.25 h, sampled at whole hours.
    lags = np.arange(-3, 4)
    corr = 0.9 - 0.1 * (lags - 0.25) ** 2

    lag, peak = hd.refined_peak(corr[None], 3)

    assert lag[0] == pytest.approx(0.25)
    assert peak[0] == pytest.approx(corr.max())


def test_refined_peak_keeps_edge_lags_and_nans():
    corr = np.array([[0.1, 0.2, 0.3], [np.nan, np.nan, np.nan]])

    lag, peak = hd.refined_peak(corr, 1)

    assert lag[0] == 1.0 and peak[0] == 0.3
    assert np.isnan(lag[1]) and np.isnan(peak[1])


def test_lead_asymmetry_is_positive_when_the_source_leads():
    corr = np.array([0.0, 0.1, 0.2, 0.5, 0.6, 0.4, 0.3])

    assert hd.lead_asymmetry(corr, 3, 2) == pytest.approx(0.5 - 0.15)


def test_class_correlation_table_keeps_pair_columns():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((500, 2))
    pairs = pl.DataFrame({"i": [0], "j": [1], "tag": ["a"]})
    classes = np.zeros((500, 1), dtype=np.int8)

    table = hd.class_correlation_table(x, pairs, classes, ["one", "two"], 3, 100)

    assert table.height == 2 and table["tag"].to_list() == ["a", "a"]
    assert table["hours"].to_list() == [500, 0]
    assert table["hour_class"].cast(pl.String).to_list() == ["one", "two"]


def test_with_class_terms_gives_each_class_its_own_coefficients():
    f = np.array([[1.0], [2.0], [3.0]])
    classes = np.array([0, 1, 1])

    out = hd.with_class_terms(f, classes, 2)

    np.testing.assert_array_equal(out, [[1, 0, 0], [2, 1, 2], [3, 1, 3]])


def test_block_folds_are_contiguous_and_balanced():
    np.testing.assert_array_equal(hd.block_folds(7, 3), [0, 0, 0, 1, 1, 2, 2])


def _sign_switching_pair(t: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """j follows i's value 2 h later with a sign set by the class of i's hour."""
    rng = np.random.default_rng(seed)
    xi = rng.standard_normal(t)
    classes = (np.arange(t) // 72 % 2).astype(np.int8)
    xj = 0.3 * rng.standard_normal(t)
    xj[2:] += np.where(classes[:-2] == 0, xi[:-2], -xi[:-2])
    return np.column_stack([xi, xj]), classes


def test_conditioned_fit_finds_a_source_the_pooled_fit_averages_away():
    x, classes = _sign_switching_pair(6000, 2)
    setup = hd.CrossFitSetup(own_lags=(0, 1), cross_lags=(0, 1, 2), folds=3)

    sums = hd.cross_fitted_sums(x, 0, 1, 1, classes, 2, setup)
    pooled = hd.gain_from_sums(sums["pooled"])
    conditioned = hd.gain_from_sums(sums["conditioned"])

    # i at origin t − 1 sets j at t + 1: a 1 h horizon sees it with lag 1.
    assert (conditioned["gain"] > 0.5).all()
    assert (pooled["gain"] < conditioned["gain"] - 0.3).all()
    # Every complete hour is scored once.
    assert pooled["rows"].sum() == pytest.approx(6000 - 1 - 2)


def test_cross_fitted_sums_ignore_left_out_hours():
    x, classes = _sign_switching_pair(3000, 3)
    classes = classes.copy()
    classes[:1000] = -1
    setup = hd.CrossFitSetup(own_lags=(0,), cross_lags=(0, 1, 2), folds=3)

    sums = hd.cross_fitted_sums(x, 0, 1, 1, classes, 2, setup)

    # The first fold has no scored hour; its days stay empty.
    assert sums["pooled"][:, :41, 0].sum() == 0
    assert sums["pooled"][..., 0].sum() == pytest.approx(2000 - 1)


def test_no_future_value_enters_the_predictors():
    # Leakage: changing both series after hour s leaves every predictor of the
    # origins t ≤ s unchanged; only targets (t + horizon > s) may change.
    rng = np.random.default_rng(4)
    x = rng.standard_normal((300, 2))
    setup = hd.CrossFitSetup(own_lags=(0, 1, 6), cross_lags=(0, 2), folds=3)
    s, horizon = 150, 4
    altered = x.copy()
    altered[s + 1 :] = 99.0

    target, own, cross = hd.pair_design(x, 0, 1, horizon, setup)
    target_a, own_a, cross_a = hd.pair_design(altered, 0, 1, horizon, setup)

    np.testing.assert_array_equal(own[: s + 1], own_a[: s + 1])
    np.testing.assert_array_equal(cross[: s + 1], cross_a[: s + 1])
    np.testing.assert_array_equal(
        target[: s + 1 - horizon], target_a[: s + 1 - horizon]
    )
    assert target[10] == x[10 + horizon, 1] and cross[10, 1] == x[8, 0]


def test_fit_rows_leave_a_gap_around_the_scored_fold():
    fold = hd.block_folds(30, 3)

    rows = hd.fit_rows(fold, 1, horizon=2, reach=3)

    # Fold 1 is hours 10–19: hours 8–9 (targets inside) and 20–22 (predictors
    # inside) are left out with it.
    np.testing.assert_array_equal(np.flatnonzero(~rows), np.arange(8, 23))


def test_gain_from_sums_reproduces_r2():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    p_own = np.array([1.5, 1.5, 3.5, 3.5])
    p_full = y.copy()
    sums = np.zeros((1, 2, 5))
    hd._accumulate(sums, np.zeros(4, int), np.array([0, 0, 1, 1]), y, p_own, p_full)

    out = hd.gain_from_sums(sums)

    sst = np.sum((y - y.mean()) ** 2)
    assert out["r2_own"][0] == pytest.approx(1 - 1.0 / sst)
    assert out["gain"][0] == pytest.approx(1.0 / sst)
    assert out["rows"][0] == 4


def test_block_weights_resample_whole_blocks():
    w = hd.block_weights(20, 50, 0, block=7)

    assert w.shape == (50, 20)
    # Days of one block always share a count.
    np.testing.assert_array_equal(w[:, 0], w[:, 6])
    np.testing.assert_array_equal(w[:, 14], w[:, 19])
    assert (w[:, ::7].sum(axis=1) == 3).all()


def test_bootstrap_gains_with_unit_weights_equal_the_point_estimate():
    rng = np.random.default_rng(5)
    sums = np.abs(rng.standard_normal((3, 2, 10, 5))) + 1
    sums[..., 0] = 24

    out = hd.bootstrap_gains(sums, np.ones((1, 10)))

    np.testing.assert_allclose(out[0], hd.gain_from_sums(sums)["gain"])


def test_pair_bootstrap_brackets_the_statistic():
    values = np.array([1.0, 2.0, 3.0, np.nan, 4.0, 5.0])

    median, lo, hi = hd.pair_bootstrap(values, 200, 0)
    mean, *_ = hd.pair_bootstrap(values, 200, 0, statistic=np.mean)

    assert median == 3.0 and lo <= 3.0 <= hi
    assert mean == 3.0


def test_lag_fit_recovers_transport_and_the_identity():
    rng = np.random.default_rng(6)
    tau = rng.uniform(-5, 5, 200)
    phase = rng.uniform(-3, 3, 200)

    exact = hd.lag_fit(tau.copy(), tau, phase)
    noisy = hd.lag_fit(0.5 * tau + 0.2 * phase, tau, phase)

    assert exact["slope"] == pytest.approx(1.0)
    assert exact["r2"] == pytest.approx(1.0) and exact["rmse_identity_h"] < 1e-12
    assert noisy["slope"] == pytest.approx(0.5)
    assert noisy["h_per_phase_hour"] == pytest.approx(0.2)
    assert noisy["r2_tau_only"] < noisy["r2"]


def test_bootstrap_fit_difference_favours_the_true_speed():
    rng = np.random.default_rng(7)
    tau_true = rng.uniform(-5, 5, 150)
    tau_other = tau_true * rng.uniform(0.3, 3.0, 150)
    lag = tau_true + 0.3 * rng.standard_normal(150)

    diff = hd.bootstrap_fit_difference(lag, tau_true, tau_other, np.zeros(150), 100, 0)

    assert (diff > 0).mean() > 0.95


def test_pair_mean_speed_uses_only_the_given_hours():
    speed = np.array([[1.0, 3.0], [10.0, 10.0]])
    pairs = pl.DataFrame({"i": [0], "j": [1]})

    out = hd.pair_mean_speed_kmh(speed, pairs, np.array([True, False]))

    assert out[0] == pytest.approx(2.0 * hd.KMH_PER_MS)


def test_speed_class_marks_missing():
    np.testing.assert_array_equal(
        hd.speed_class(np.array([1.0, 5.0, 9.0, np.nan]), [3.0, 7.0]), [0, 1, 2, -1]
    )


def _sums(gains: np.ndarray, rows: int = 240, days: int = 14) -> np.ndarray:
    """``[P, C, D, 5]`` sums whose gain is ``gains`` ``[P, C]``: y has unit
    variance per day, the own model explains nothing, the full model ``gain``."""
    p, c = gains.shape
    sums = np.zeros((p, c, days, 5))
    per_day = rows / days
    sums[..., 0] = per_day
    sums[..., 2] = per_day  # Σy² with Σy = 0: SST = n
    sums[..., 3] = per_day
    sums[..., 4] = per_day * (1 - gains)[..., None]
    return sums


def test_with_all_hours_adds_a_summed_class():
    sums = _sums(np.array([[0.1, 0.3]]))

    out = hd.with_all_hours(sums)

    assert out.shape == (1, 3, 14, 5)
    assert hd.gain_from_sums(out)["gain"][0, 2] == pytest.approx(0.2)


def test_median_gain_table_groups_pairs_and_drops_short_classes():
    gains = np.array([[0.1, 0.0], [0.3, 0.0], [0.2, 0.5]])
    sums = _sums(gains)
    sums[2, 1] /= 10  # 24 scored hours: too few

    table = hd.median_gain_table(
        sums, ["a", "a", "b"], ["x", "y"], hd.block_weights(14, 50, 0), min_rows=100
    )

    row = table.filter((pl.col("group") == "a") & (pl.col("hour_class") == "x"))
    assert row["gain"][0] == pytest.approx(0.2) and row["pairs"][0] == 2
    assert row["gain_lo"][0] <= 0.2 <= row["gain_hi"][0]
    assert table.filter(pl.col("group") == "b")["hour_class"].to_list() == ["x"]


def test_paired_difference_table_compares_a_pair_with_its_reverse():
    forward = _sums(np.array([[0.3, 0.0], [0.2, 0.0]]))
    reverse = _sums(np.array([[0.1, 0.2], [0.1, 0.1]]))

    table = hd.paired_difference_table(
        forward, reverse, ["agree", "disagree"], hd.block_weights(14, 50, 0)
    )

    assert table["difference"].to_list() == pytest.approx([0.15, -0.15])
    assert table["forward_higher_share"].to_list() == [1.0, 0.0]


def test_class_summary_reports_medians_per_group():
    table = pl.DataFrame(
        {
            "direction": ["up", "up", "up", "down"],
            "hour_class": ["toward"] * 4,
            "hours": [200, 300, 400, 500],
            "peak": [0.5, 0.6, 0.7, 0.4],
            "lag_h": [1.0, 2.0, 3.0, -1.0],
            "lead_asymmetry": [0.1, 0.2, np.nan, -0.1],
        }
    )

    out = hd.class_summary(table, ["direction", "hour_class"], "lead_asymmetry", 50, 0)

    up = out.filter(pl.col("direction") == "up").row(0, named=True)
    assert up["pairs"] == 2 and up["lead_asymmetry"] == pytest.approx(0.15)
    assert up["median_hours"] == 250


def test_leader_table_follows_the_hourly_upwind_group():
    # Group 1 lies east of group 0. When the wind blows east, 0 leads 1 by 2 h;
    # when it blows west, 1 leads 0. SIGEL says the wind always comes from the
    # west, so 0 is upwind by the fixed direction.
    rng = np.random.default_rng(8)
    t = 6000
    east = (np.arange(t) // 100 % 3) != 0
    driver = rng.standard_normal(t + 4)
    x = 0.2 * rng.standard_normal((t, 2))
    x[:, 0] += np.where(east, driver[2 : t + 2], driver[:t])
    x[:, 1] += np.where(east, driver[:t], driver[2 : t + 2])
    u = np.column_stack([np.where(east, 5.0, -5.0)] * 2)
    v = np.zeros((t, 2))
    pairs = pl.DataFrame(
        {
            "i": [0, 1],
            "j": [1, 0],
            "distance_km": [100.0, 100.0],
            "bearing_deg": [90.0, 270.0],
            "upwind": [True, False],
        }
    )

    table = hd.leader_table(x, u, v, pairs, 4)
    rows = {r["subset"]: r for r in table.iter_rows(named=True)}

    # One lag of r ≈ 1 among the 4 averaged (max_lag caps the window): ≈ 0.25.
    i_up, j_up = rows["i upwind this hour"], rows["j upwind this hour"]
    assert table.height == 3
    assert i_up["asymmetry"] > 0.15 and i_up["leader_upwind_hourly"]
    assert j_up["asymmetry"] < -0.15 and j_up["leader_upwind_hourly"]
    assert i_up["hourly_matches_sigel"] and not j_up["hourly_matches_sigel"]
    # In the westerly hours the leader (j) is SIGEL's downwind group.
    assert j_up["leader_upwind_sigel"] is False
    assert rows["all hours"]["leader_upwind_sigel"] is True
    assert i_up["hours"] > j_up["hours"] > 0

    summary = hd.leader_summary(table, 20, 0)
    contradicts = summary.filter(pl.col("test").str.contains("contradicts")).row(
        0, named=True
    )
    assert contradicts["cells"] == 1 and contradicts["share"] == 1.0


def test_regime_lags_measure_each_regime_on_its_own_hours():
    rng = np.random.default_rng(9)
    t = 5000
    regime = (np.arange(t) // 200 % 2).astype(np.int64)
    driver = rng.standard_normal(t + 3)
    x = np.column_stack(
        [driver[3 : t + 3], np.where(regime == 0, driver[2 : t + 2], driver[:t])]
    )
    pairs = pl.DataFrame({"i": [0], "j": [1]})

    lags = hd.regime_lags(x, regime, pairs, 5)

    assert lags[0][0] == pytest.approx(1.0, abs=0.2)
    assert lags[1][0] == pytest.approx(3.0, abs=0.2)


def test_leader_table_has_no_leader_without_shared_hours():
    # The groups never have a value in the same hour.
    x = np.full((200, 2), np.nan)
    x[:100, 0] = x[100:, 1] = np.random.default_rng(0).standard_normal(100)
    u, v = np.full((200, 2), 5.0), np.zeros((200, 2))
    pairs = pl.DataFrame(
        {
            "i": [0, 1],
            "j": [1, 0],
            "distance_km": [100.0, 100.0],
            "bearing_deg": [90.0, 270.0],
            "upwind": [True, False],
        }
    )

    table = hd.leader_table(x, u, v, pairs, 4)

    assert table["leader_upwind_sigel"].null_count() == table.height
    summary = hd.leader_summary(table, 20, 0)
    assert summary["cells"].to_list() == [0] * summary.height
