"""Cross-region EDA: circular lagged correlation, its null, the nested ridge sweep."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.eda import cross_region as cr
from scripts.eda import graph_ceiling as gc
from scripts.eda.hourly_direction import block_weights

SETUP = cr.NestedSetup(own_lags=(0, 1), cross_lags=(0, 1), split=2 / 3, horizons=(1, 3))


def _rng() -> np.random.Generator:
    return np.random.default_rng(0)


def _direct_correlation(x: np.ndarray, y: np.ndarray, lag: int) -> float:
    """corr(x[t], y[t + lag]) over hours where both exist."""
    t = len(x)
    a, b = (x[: t - lag], y[lag:]) if lag >= 0 else (x[-lag:], y[: t + lag])
    keep = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[keep], b[keep])[0, 1])


def test_circular_correlation_matches_direct_lagged_correlation_with_gaps():
    x = _rng().normal(size=(400, 2))
    y = _rng().normal(size=(400, 3)) + 0.5 * np.roll(x[:, :1], 3, axis=0)
    x[50:60, 0] = np.nan
    y[200:230, 1] = np.nan
    period = cr.circular_period(400, 12, block=24)

    r = cr.circular_correlation(x, y, period, min_hours=10)

    assert r.shape == (2, 3, period)
    for a in range(2):
        for b in range(3):
            for lag in (-12, -3, 0, 3, 12):
                expected = _direct_correlation(x[:, a], y[:, b], lag)
                assert r[a, b, lag % period] == pytest.approx(expected, abs=1e-5)


def test_positive_lag_means_x_leads():
    x = _rng().normal(size=(500, 1))
    y = np.roll(x, 5, axis=0)  # y[t] = x[t − 5]: x leads by 5 h

    r = cr.circular_correlation(x, y, cr.circular_period(500, 10, 24))[0, 0]

    assert r[5] == pytest.approx(1.0, abs=1e-6)
    assert abs(r[-5]) < 0.2


def test_circular_period_is_whole_blocks_and_leaves_room_for_lags():
    p = cr.circular_period(1000, 72, block=168)

    assert p % 168 == 0
    assert p >= 1072
    assert p - 168 < 1072


def test_null_shifts_stay_away_from_the_true_alignment():
    shifts = cr.null_shifts(168 * 20, block=168, min_blocks=4)

    assert shifts.min() == 4 * 168
    assert shifts.max() == 16 * 168
    assert np.all(shifts % 168 == 0)


def test_lags_and_null_index_shifted_lags():
    period = 50
    r = np.arange(period, dtype=float)

    observed, null = cr.lags_and_null(r, max_lag=2, shifts=np.array([10, 20]))

    np.testing.assert_array_equal(observed, [48, 49, 0, 1, 2])
    np.testing.assert_array_equal(null, [[8, 9, 10, 11, 12], [18, 19, 20, 21, 22]])


def test_null_of_a_true_lead_is_centred_on_zero_and_the_lead_is_significant():
    rng = _rng()
    t = 168 * 30
    common = rng.normal(size=t)
    x = (common + rng.normal(size=t))[:, None]
    y = (np.roll(common, 6) + rng.normal(size=t))[:, None]
    period = cr.circular_period(t, 24)
    shifts = cr.null_shifts(period)

    observed, null = cr.lags_and_null(
        cr.circular_correlation(x, y, period)[0, 0], 24, shifts
    )
    table = cr.lead_table(observed, null, 24, ("x", "y"))
    best = cr.max_lead_test(observed, null, 24, ("x", "y"))

    row = table.filter((table["leader"] == "x") & (table["lead_h"] == 6)).row(
        0, named=True
    )
    assert row["r"] == pytest.approx(0.5, abs=0.05)
    assert row["null_lo"] < 0 < row["null_hi"]
    assert row["p_value"] == pytest.approx(1 / (1 + len(shifts)))
    x_leads = best.filter(best["leader"] == "x").row(0, named=True)
    y_leads = best.filter(best["leader"] == "y").row(0, named=True)
    assert x_leads["lead_h"] == 6 and x_leads["p_value"] < 0.05
    assert y_leads["p_value"] > 0.05


def test_regional_index_averages_the_members_present():
    x = np.array([[1.0, 3.0, 10.0], [np.nan, 5.0, 10.0], [np.nan, np.nan, 10.0]])

    out = cr.regional_index(x, np.array([True, True, False]))

    np.testing.assert_array_equal(out[:2], [2.0, 5.0])
    assert np.isnan(out[2])


def test_trailing_mean_uses_only_the_past():
    x = np.array([1.0, 2.0, 3.0, np.nan, 5.0, 6.0])

    out = cr.trailing_mean(x, 2)

    assert np.isnan(out[0])
    np.testing.assert_allclose(out[1:], [1.5, 2.5, 3.0, 5.0, 5.5])
    later = x.copy()
    later[4:] = 99.0
    np.testing.assert_array_equal(cr.trailing_mean(later, 2)[:4], out[:4])


def test_ridge_paths_match_one_horizon_at_a_time():
    rng = _rng()
    x = np.column_stack([np.ones(200), rng.normal(size=(200, 4))])
    y = rng.normal(size=(200, 3))
    owner = np.array([gc.INTERCEPT, gc.OWN, 0, 1, 1])
    own, src = owner < 0, owner >= 0
    alphas = (0.01, 1.0)
    rows = np.ones(200, dtype=bool)
    m = gc.Moments(x.T @ x, x.T @ y, (y**2).sum(0), y.sum(0), 200)

    multi = cr.ridge_paths(m, own, src, alphas)

    for h in range(3):
        single = gc.ridge_path(gc.moments(x, y[:, h], rows), own, src, alphas)
        np.testing.assert_allclose(multi[:, :, h], single, atol=1e-10)
    sse = cr.path_sse(m, multi)
    for a in range(2):
        for h in range(3):
            residual = y[:, h] - x @ multi[:, a, h]
            assert sse[a, h] == pytest.approx(residual @ residual)


def test_fixed_penalty_columns_match_a_direct_two_penalty_solve():
    rng = _rng()
    n = 300
    x = np.column_stack([np.ones(n), rng.normal(size=(n, 5))])
    y = rng.normal(size=(n, 2))
    owner = np.array([gc.INTERCEPT, gc.OWN, 0, 0, 1, 1])
    own, fixed, src = owner < 0, owner == 0, owner == 1
    m = gc.Moments(x.T @ x, x.T @ y, (y**2).sum(0), y.sum(0), n)

    path = cr.ridge_paths(m, own, src, (0.5,), fixed=fixed, fixed_alpha=2.0)

    penalty = np.diag(np.where(fixed, 2.0, np.where(src, 0.5, 0.0)) * n)
    direct = np.linalg.solve(x.T @ x + penalty, x.T @ y)
    np.testing.assert_allclose(path[:, 0, :], direct, atol=1e-10)


def test_cross_block_of_noise_is_shrunk_to_the_in_region_model():
    rng = _rng()
    t = 3000
    driver = rng.normal(size=t)
    x = np.column_stack(
        [
            np.roll(driver, 2) + 0.5 * rng.normal(size=t),
            driver,
            *rng.normal(size=(6, t)),
        ]
    )
    region = np.array(["a", "a", *["b"] * 6])

    sums, table = cr.nested_sweep(x, region, [0], SETUP)
    g = cr.gains(cr.model_r2(sums))

    assert g["in-region over own"][0, 0] > 0.3
    assert np.all(np.abs(g[cr.CROSS_ADDED][0]) < 0.005)
    both = table.filter(table["model"] == cr.BOTH)
    assert both["alpha"].min() >= 1.0


def _sweep_data(t: int = 3000) -> tuple[np.ndarray, np.ndarray]:
    """Three groups: 0 and 1 in region a, 2 in region b. Group 2 leads group 0 by
    3 h; group 1 is noise."""
    rng = _rng()
    driver = rng.normal(size=t)
    x = np.column_stack(
        [
            np.roll(driver, 3) + 0.3 * rng.normal(size=t),
            rng.normal(size=t),
            driver,
        ]
    )
    return x, np.array(["a", "a", "b"])


def test_nested_sweep_credits_the_leading_cross_region_source():
    x, region = _sweep_data()

    sums, table = cr.nested_sweep(x, region, [0], SETUP)
    g = cr.gains(cr.model_r2(sums))

    assert sums.shape[:2] == (1, 2)
    # Group 2 leads by 3 h: its lag 0 is group 0 at t + 3. At h = 1, group 0 needs
    # the driver at t − 2, which no lag (0, 1) of the source holds.
    assert g["cross added to in-region"][0, 1] > 0.5
    assert g["cross alone over own"][0, 1] > 0.5
    assert abs(g["cross added to in-region"][0, 0]) < 0.02
    assert np.all(np.abs(g["in-region over own"][0]) < 0.02)
    assert set(table["model"]) == set(cr.MODELS)


def test_nested_sweep_reads_no_source_value_after_the_origin():
    # No leakage: the source is the target's own future noise. A model that read
    # the source at t + h would explain the target; one that reads ≤ t cannot.
    rng = _rng()
    t = 3000
    noise = rng.normal(size=t)
    x = np.column_stack([noise, rng.normal(size=t), noise])

    sums, _ = cr.nested_sweep(x, np.array(["a", "a", "b"]), [0], SETUP)
    g = cr.gains(cr.model_r2(sums))

    assert np.all(np.abs(g["cross added to in-region"]) < 0.02)


def test_scored_days_start_at_the_cut_and_rows_after_cut_plus_h():
    x, region = _sweep_data(2400)
    design = cr.target_design(x, 0, [1, 2], SETUP)

    sums, _, counts = cr.nested_day_sums(
        design, x[:, 0], np.array([1]), np.array([2]), SETUP
    )

    cut = int(2400 * SETUP.split)
    t_lo = np.arange(2400)
    for k, h in enumerate(SETUP.horizons):
        expected = (t_lo >= cut + h) & (t_lo < 2400 - h) & design.valid
        assert sums[k, :, 0].sum() == expected.sum()
    assert counts["fit_rows"] < cut


def test_bootstrap_with_unit_weights_equals_the_point_estimate():
    x, region = _sweep_data()
    sums, _ = cr.nested_sweep(x, region, [0, 1], SETUP)
    days = sums.shape[2]

    boot = cr.bootstrap_r2(sums, np.ones((2, days)))
    summary = cr.gain_summary(sums, block_weights(days, 50, 0), SETUP.horizons)

    np.testing.assert_allclose(boot[0], cr.model_r2(sums))
    row = summary.filter(
        (summary["comparison"] == "cross added to in-region")
        & (summary["horizon"] == 1)
    ).row(0, named=True)
    assert row["lo"] <= row["gain"] <= row["hi"]
    assert row["targets"] == 2


def test_max_lead_test_reports_the_sign_and_skips_all_nan_elements():
    observed = np.array([[0.0, 0.1, -0.4, 0.2, 0.0], [np.nan] * 5])
    null = np.zeros((2, 3, 5))
    null[1] = np.nan

    out = cr.max_lead_test(observed, null, 2, ("x", "y"))

    x_first = out.filter((out["leader"] == "x") & (out["element"] == 0)).row(
        0, named=True
    )
    assert x_first["r_at_max"] == pytest.approx(-0.4)
    assert x_first["lead_h"] == 0
    assert x_first["p_value"] == pytest.approx(1 / 4)
    empty = out.filter(out["element"] == 1)
    assert empty["p_value"].is_nan().all()
    assert empty["lead_h"].is_null().all()


def test_max_lead_test_gives_no_p_value_without_a_null():
    # Every shift NaN (too few common hours): the +1 terms alone would give p = 1.
    observed = np.array([0.1, 0.2, 0.3])
    null = np.full((20, 3), np.nan)

    out = cr.max_lead_test(observed, null, 1, ("x", "y"))

    assert out["p_value"].is_nan().all()
    assert out["null_q95"].is_nan().all()
    assert out["max_abs_r"].to_list() == pytest.approx([0.3, 0.2])


def test_shift_columns_keeps_hour_of_day_and_other_columns():
    t = 24 * 7 * 3
    x = np.tile(np.arange(t, dtype=float)[:, None], (1, 2))

    out = cr.shift_columns(x, np.array([False, True]), 168)

    np.testing.assert_array_equal(out[:, 0], x[:, 0])
    np.testing.assert_array_equal(out[168:, 1], x[:-168, 1])
    np.testing.assert_array_equal(out[:, 1] % 24, x[:, 0] % 24)
    with pytest.raises(ValueError):
        cr.shift_columns(x, np.array([False, True]), 100)


def test_nested_sweep_fits_a_target_that_is_alone_in_its_region():
    # With no in-region source the in-region penalty is NaN; the cross block must
    # still be fitted, and is then the same model as "cross alone".
    x, _ = _sweep_data()
    x = x[:, [0, 2]]

    sums, _ = cr.nested_sweep(x, np.array(["a", "b"]), [0], SETUP)
    r2 = dict(zip(cr.MODELS, cr.model_r2(sums)[0].T, strict=True))

    assert r2[cr.BOTH][1] > 0.5
    np.testing.assert_allclose(r2[cr.BOTH], r2[cr.CROSS_ONLY])
    np.testing.assert_allclose(r2[cr.IN_REGION], r2[cr.OWN])


def test_lead_table_gives_no_p_value_without_an_observed_correlation():
    observed = np.array([np.nan, 0.1, 0.2])
    null = np.full((20, 3), 0.05)

    table = cr.lead_table(observed, null, 1, ("x", "y"))

    no_data = table.filter((table["leader"] == "y") & (table["lead_h"] == 1))
    assert no_data["p_value"].is_nan().all()
    with_data = table.filter((table["leader"] == "x") & (table["lead_h"] == 1))
    assert with_data["p_value"].item() == pytest.approx(1 / 21)


def test_lead_table_gives_no_interval_or_p_value_without_a_null():
    observed = np.array([0.1, 0.1, 0.1])
    null = np.full((20, 3), np.nan)

    table = cr.lead_table(observed, null, 1, ("x", "y"))

    for column in ("null_lo", "null_hi", "p_value"):
        assert table[column].is_nan().all()


def test_nested_sweep_without_cross_sources_keeps_the_in_region_model():
    # One region only: in-region + cross must reduce to the in-region model, not drop
    # the in-region block and fall back to own history.
    x, _ = _sweep_data()

    sums, _ = cr.nested_sweep(x, np.array(["a", "a", "a"]), [0], SETUP)
    r2 = dict(zip(cr.MODELS, cr.model_r2(sums)[0].T, strict=True))

    assert r2[cr.IN_REGION][1] > 0.5
    np.testing.assert_allclose(r2[cr.BOTH], r2[cr.IN_REGION])
    np.testing.assert_allclose(r2[cr.CROSS_ONLY], r2[cr.OWN])
