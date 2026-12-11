"""Graph-ceiling EDA: designs, least squares on moments, source sets, ramps."""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl
import pytest
from sklearn.linear_model import Lasso, LinearRegression

from scripts.eda import graph_ceiling as gc
from scripts.eda import spatial_decay as sd

SETUP = sd.GainSetup(own_lags=(0, 1), cross_lags=(0, 1), split=2 / 3, seed=0)


def _rng() -> np.random.Generator:
    return np.random.default_rng(0)


def test_channel_columns_lag_fill_and_flag_missing_values():
    values = np.array([[1.0], [np.nan], [3.0], [4.0]])
    channel = gc.Channel("cf", values, lags=(0, 1), fill=True, indicator=True)

    block, names = gc.channel_columns(channel, 0)

    assert names == ["cf_lag0", "cf_lag1", "cf_missing"]
    np.testing.assert_array_equal(block[:, 0], [1, 0, 3, 4])
    # Lag 1 at row 0 is before the data: filled like a missing value.
    np.testing.assert_array_equal(block[:, 1], [0, 1, 0, 3])
    np.testing.assert_array_equal(block[:, 2], [0, 1, 0, 0])


def test_design_uses_no_value_after_the_origin():
    # No leakage: changing every value after origin t must not change row t.
    x = _rng().normal(size=(50, 3))
    later = x.copy()
    later[30:] = 99.0
    own = [gc.Channel("cf", x, (0, 1, 2), fill=False)]
    src = [gc.Channel("cf", x, (0, 3), fill=True)]

    a = gc.design_matrix(own, src, 0, [1, 2])
    b = gc.design_matrix(
        [gc.Channel("cf", later, (0, 1, 2), fill=False)],
        [gc.Channel("cf", later, (0, 3), fill=True)],
        0,
        [1, 2],
    )

    np.testing.assert_array_equal(a.x[:30], b.x[:30])
    assert list(a.owner) == [gc.INTERCEPT, *[gc.OWN] * 3, 1, 1, 2, 2]


def test_unfilled_own_nan_invalidates_the_row_but_filled_source_nan_does_not():
    x = np.ones((5, 2))
    x[2, 0] = np.nan
    x[3, 1] = np.nan

    d = gc.design_matrix(
        [gc.Channel("cf", x, (0,), fill=False)],
        [gc.Channel("cf", x, (0,), fill=True)],
        0,
        [1],
    )

    np.testing.assert_array_equal(d.valid, [True, True, False, True, True])


def test_ridge_on_moments_matches_least_squares_and_shrinks_only_sources():
    rng = _rng()
    x = np.column_stack([np.ones(400), rng.normal(size=(400, 3))])
    y = x @ [0.5, 1.0, 2.0, -1.0] + rng.normal(scale=0.1, size=400)
    m = gc.moments(x, y, np.ones(400, dtype=bool))
    own = np.array([True, True, False, False])

    ols, shrunk = gc.ridge_path(m, own, ~own, [1e-12, 1e3]).T

    reference = LinearRegression(fit_intercept=False).fit(x, y).coef_
    np.testing.assert_allclose(ols, reference, atol=1e-6)
    # Sources shrunk to ~0: the own columns become least squares on their own.
    own_only = LinearRegression(fit_intercept=False).fit(x[:, own], y).coef_
    assert np.abs(shrunk[2:]).max() < 0.01
    np.testing.assert_allclose(shrunk[:2], own_only, atol=0.02)
    residual = y - x @ ols
    assert gc.sse(m, ols) == pytest.approx(residual @ residual, rel=1e-6)


def test_ridge_path_matches_a_direct_solve_with_unpenalised_own_columns():
    rng = _rng()
    x = np.column_stack([np.ones(300), rng.normal(size=(300, 4))])
    y = rng.normal(size=300)
    m = gc.moments(x, y, np.ones(300, dtype=bool))
    own = np.array([True, True, False, False, False])
    alpha = 0.3

    coef = gc.ridge_path(m, own, ~own, [alpha])[:, 0]

    penalty = np.diag(alpha * 300 * (~own).astype(float))
    direct = np.linalg.solve(x.T @ x + penalty, x.T @ y)
    np.testing.assert_allclose(coef, direct, atol=1e-6)


def test_moments_add_and_subtract_by_rows():
    rng = _rng()
    x, y = rng.normal(size=(20, 2)), rng.normal(size=20)
    first = np.arange(20) < 8

    whole = gc.moments(x, y, np.ones(20, dtype=bool))
    parts = gc.moments(x, y, first) + gc.moments(x, y, ~first)

    np.testing.assert_allclose(parts.xx, whole.xx)
    assert (whole - gc.moments(x, y, first)).n == 12
    assert whole.sst == pytest.approx(((y - y.mean()) ** 2).sum())


def test_fold_blocks_are_contiguous_and_cover_the_rows():
    rows = np.array([True, False, True, True, True, False, True])

    blocks = gc.fold_blocks(rows, 2)

    assert [list(np.flatnonzero(b)) for b in blocks] == [[0, 2, 3], [4, 6]]


def test_ridge_cv_shrinks_a_useless_source_harder_than_a_useful_one():
    rng = _rng()
    n = 3000
    own, useful, noise = rng.normal(size=(3, n))
    y = own + 0.5 * useful + rng.normal(scale=0.5, size=n)
    x = np.column_stack([np.ones(n), own, useful, noise])
    folds = [gc.moments(x, y, b) for b in gc.fold_blocks(np.ones(n, bool), 5)]
    own_cols = np.array([True, True, False, False])

    a_useful, _ = gc.fit_ridge(
        folds, own_cols, np.array([0, 0, 1, 0], bool), gc.RIDGE_ALPHAS
    )
    a_noise, _ = gc.fit_ridge(
        folds, own_cols, np.array([0, 0, 0, 1], bool), gc.RIDGE_ALPHAS
    )

    assert a_noise > a_useful


def test_lasso_on_moments_matches_scikit_learn_with_unpenalised_own_columns():
    rng = _rng()
    n = 2000
    own = rng.normal(size=n)
    src = rng.normal(size=(n, 4))
    y = 1.0 + own + src @ [0.8, 0.0, 0.0, -0.3] + rng.normal(scale=0.5, size=n)
    x = np.column_stack([np.ones(n), own, src])
    m = gc.moments(x, y, np.ones(n, dtype=bool))
    own_cols = np.array([True, True, False, False, False, False])
    alpha = 0.05

    coef = gc.lasso_from_moments(m, own_cols, ~own_cols, np.array([alpha]))[:, 0]

    # Reference: partial the own columns out by hand, then scikit-learn's lasso.
    xo = x[:, own_cols]
    resid_src = src - xo @ np.linalg.lstsq(xo, src, rcond=None)[0]
    resid_y = y - xo @ np.linalg.lstsq(xo, y, rcond=None)[0]
    ref = Lasso(alpha=alpha, fit_intercept=False, tol=1e-10).fit(resid_src, resid_y)
    np.testing.assert_allclose(coef[2:], ref.coef_, atol=1e-4)
    assert coef[3] == 0.0 and coef[4] == 0.0 and coef[2] > 0.5


def _pairs() -> pl.DataFrame:
    # Target 0 at the origin, wind from the east (blows west): node 1 east
    # (upwind, along), node 2 west (downwind, along), node 3 north (across),
    # node 4 farther east (upwind, along).
    nodes = pl.DataFrame(
        {
            "index": [0, 1, 2, 3, 4],
            sd.GROUP: list("abcde"),
            "latitude": [0.0, 0.0, 0.0, 0.5, 0.0],
            "longitude": [0.0, 0.5, -0.6, 0.0, 1.5],
            "prevailing_from_deg": [90.0] * 5,
        }
    )
    return sd.pair_geometry(nodes)


def test_source_sets_by_family_sorted_by_distance():
    sets = {(s.family, s.k): list(s.nodes) for s in gc.source_sets(_pairs(), 0, (1, 5))}

    assert sets[(gc.NEAREST, 1)] == [1]
    assert sets[(gc.UPWIND, 5)] == [1, 4]
    assert sets[(gc.DOWNWIND, 5)] == [2]
    assert sets[(gc.UPWIND_HALF, 5)] == [1, 4]
    assert sorted(sets[(gc.ALL, None)]) == [1, 2, 3, 4]


def test_wind_angle_is_zero_upwind_and_180_downwind():
    pairs = _pairs().filter(pl.col("j") == 0).with_columns(gc.wind_angle().alias("a"))
    angle = dict(zip(pairs["i"], pairs["a"], strict=True))

    assert angle[1] == pytest.approx(0, abs=1e-6)
    assert angle[2] == pytest.approx(180, abs=1e-6)
    assert angle[3] == pytest.approx(90, abs=1)


def _lead_lag_series(n: int) -> np.ndarray:
    # Node 1 leads node 0 by 4 h; node 2 is noise.
    rng = _rng()
    driver = np.convolve(rng.normal(size=n + 50), np.ones(6) / 6, mode="same")[: n + 4]
    x = np.column_stack(
        [driver[:n] + 0.3 * rng.normal(size=n), driver[4:], rng.normal(size=n)]
    )
    return x


def test_target_sweep_finds_the_leading_source_and_not_the_noise():
    x = _lead_lag_series(3000)
    design = gc.design_matrix(
        [gc.Channel("cf", x, (0, 1), fill=False)],
        [gc.Channel("cf", x, (0, 1), fill=True)],
        0,
        [1, 2],
    )
    gc.standardise(design, design.valid)
    sets = [
        gc.SourceSet("lead", 1, np.array([1])),
        gc.SourceSet("noise", 1, np.array([2])),
        gc.SourceSet(gc.ALL, None, np.array([1, 2])),
    ]

    result = gc.target_sweep(design, x[:, 0], sets, (4,), SETUP, lasso_horizons=(4,))

    gain = {
        r["family"]: (r["sse_own"] - r["sse_full"]) / r["sst"] for r in result.scores
    }
    assert gain["lead"] > 0.3 and abs(gain["noise"]) < 0.01
    assert gain[f"{gc.ALL} (lasso)"] > 0.3
    kept = {w["source"]: w["kept"] for w in result.weights}
    assert kept[1]


def test_target_sweep_scores_after_the_split_plus_horizon():
    x = _lead_lag_series(3000)
    design = gc.design_matrix([gc.Channel("cf", x, (0,), fill=False)], [], 0, [])
    sets = [gc.SourceSet(gc.ALL, None, np.array([], dtype=int))]

    result = gc.target_sweep(design, x[:, 0], sets, (6,), SETUP)

    row = result.scores[0]
    cut = int(3000 * SETUP.split)
    # Scored rows start h after the cut and need a target at t + h.
    assert row["n"] == 3000 - 6 - (cut + 6)
    assert row["sse_full"] == pytest.approx(row["sse_own"])


def test_ramp_masks_mark_changes_at_or_above_the_threshold():
    cf = np.array([[0.1], [0.5], [0.55], [np.nan], [0.2]])
    thresholds = gc.ramp_thresholds(cf, (1,), (0.5,))

    masks = gc.ramp_masks(cf, thresholds)(0)(1)

    size = gc.ramp_size(cf, 1)[:, 0]
    np.testing.assert_allclose(size[:2], [0.4, 0.05])
    assert masks == {"ramp_q0.5": masks["ramp_q0.5"]}
    assert masks["ramp_q0.5"].tolist() == [True, False, False, False, False]


def test_ramp_errors_derive_calm_hours_from_all_minus_ramp():
    keys = {"target": 0, "horizon": 4, "family": "upwind", "k": 5}
    scores = pl.DataFrame(
        [
            keys | {"subset": "all", "n": 100, "sse_own": 10.0, "sse_full": 8.0},
            keys | {"subset": "ramp_q0.9", "n": 10, "sse_own": 4.0, "sse_full": 2.0},
        ]
    )

    out = gc.ramp_errors(scores).sort("stratum")

    calm, ramp = out.row(0, named=True), out.row(1, named=True)
    assert ramp["quantile"] == 0.9 and ramp["mse_reduction"] == pytest.approx(0.5)
    assert calm["n"] == 90 and calm["mse_own"] == pytest.approx(6 / 90)
    assert calm["mse_reduction"] == pytest.approx(0)


def test_present_at_horizon_looks_at_t_plus_h():
    main = np.array([[1.0], [np.nan], [2.0], [3.0]])

    mask = gc.present_at_horizon(main)(0)(1)["main"]

    assert mask.tolist() == [False, True, True, False]


def test_complete_lags_needs_every_lag():
    series = np.array([1.0, np.nan, 2.0, 3.0, 4.0])

    assert gc.complete_lags(series, (0, 1)).tolist() == [
        False,
        False,
        False,
        True,
        True,
    ]


def test_ridge_path_handles_exactly_collinear_own_columns():
    # Intercept = present + missing indicator: least squares is still defined.
    rng = _rng()
    n = 500
    missing = (rng.random(n) < 0.1).astype(float)
    own = rng.normal(size=n)
    src = rng.normal(size=n)
    x = np.column_stack([np.ones(n), 1 - missing, missing, own, src])
    y = own + 0.5 * src + rng.normal(scale=0.1, size=n)
    m = gc.moments(x, y, np.ones(n, dtype=bool))
    own_cols = np.array([True, True, True, True, False])

    coef = gc.ridge_path(m, own_cols, ~own_cols, [1e-6])[:, 0]

    assert np.isfinite(coef).all()
    np.testing.assert_allclose(coef[3:], [1.0, 0.5], atol=0.02)


def test_target_sweep_folds_ignore_rows_without_any_target():
    # Filled inputs make every row valid; the first 1800 hours have no target, as
    # before a group is commissioned. Every fold must still have training rows.
    x = _lead_lag_series(4000)
    y = x[:, 0].copy()
    y[:1800] = np.nan
    design = gc.design_matrix(
        [gc.Channel("cf", x, (0,), fill=True)],
        [gc.Channel("cf", x, (0,), fill=True)],
        0,
        [1],
    )
    sets = [gc.SourceSet("lead", 1, np.array([1]))]

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        result = gc.target_sweep(design, y, sets, (4,), SETUP)

    assert np.isfinite(result.scores[0]["sse_full"])
