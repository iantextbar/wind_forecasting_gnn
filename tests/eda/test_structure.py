import numpy as np
import polars as pl
import pytest

from scripts.eda.structure import (
    angle_difference_deg,
    autocorrelation,
    bearing_deg,
    circular_mean_deg,
    held_out_best,
    lagged_correlations,
    moving_average,
    pair_sectors,
    peak_lag,
    predictor_gain,
)


def test_bearings_point_to_the_cardinal_directions():
    frame = pl.DataFrame({"lat2": [1.0, 0.0, -1.0, 0.0], "lon2": [0.0, 1.0, 0.0, -1.0]})

    bearings = frame.select(
        bearing_deg(pl.lit(0.0), pl.lit(0.0), pl.col("lat2"), pl.col("lon2"))
    ).to_series()

    assert bearings.to_list() == pytest.approx([0.0, 90.0, 180.0, 270.0])


def test_circular_mean_crosses_north_correctly():
    frame = pl.DataFrame({"d": [350.0, 10.0]})

    mean = frame.select(circular_mean_deg(pl.col("d"))).item()

    assert min(mean, 360 - mean) == pytest.approx(0.0, abs=1e-9)


def test_angle_difference_takes_the_short_way_round():
    frame = pl.DataFrame({"a": [350.0, 90.0, 0.0], "b": [10.0, 270.0, 0.0]})

    diff = frame.select(angle_difference_deg(pl.col("a"), pl.col("b"))).to_series()

    assert diff.to_list() == pytest.approx([20.0, 180.0, 0.0])


def test_lagged_correlations_find_the_leader():
    rng = np.random.default_rng(0)
    signal = rng.standard_normal(500)
    # Node 1 repeats node 0 two hours later.
    x = np.column_stack([signal, np.roll(signal, 2)])
    x[:2, 1] = np.nan

    corr = lagged_correlations(x, max_lag=3)

    best = int(np.nanargmax(corr[:, 0, 1])) - 3
    assert best == 2
    assert corr[2 + 3, 0, 1] == pytest.approx(1.0, abs=1e-2)
    assert corr[3, 0, 0] == pytest.approx(1.0)


def test_masked_hours_do_not_count_as_zeros():
    rng = np.random.default_rng(1)
    signal = rng.standard_normal(400)
    x = np.column_stack([signal, signal.copy()])
    x[::3, 1] = np.nan  # a third of node 1 masked

    corr = lagged_correlations(x, max_lag=0)

    assert corr[0, 0, 1] == pytest.approx(1.0)


def test_autocorrelation_of_a_slow_series_decays_with_lag():
    t = np.arange(1000)
    x = np.sin(2 * np.pi * t / 200)[:, None]

    acf = autocorrelation(x, [0, 10, 50, 100])[:, 0]

    assert acf[0] == pytest.approx(1.0)
    assert acf[0] > acf[1] > acf[2] > acf[3]
    assert acf[3] == pytest.approx(-1.0, abs=0.05)


def test_moving_average_ignores_missing_values_and_needs_enough_of_them():
    x = np.array([[1.0], [np.nan], [3.0], [5.0], [np.nan]])

    avg = moving_average(x, window=3, min_count=2)[:, 0]

    # Windows: [1], [1, nan, 3], [nan, 3, 5], [3, 5, nan], [5, nan].
    assert np.isnan(avg[0])
    assert avg[1:4].tolist() == [2.0, 4.0, 4.0]
    assert np.isnan(avg[4])


def test_predictor_gain_matches_least_squares():
    rng = np.random.default_rng(0)
    t, h = 5000, 3
    x = rng.standard_normal((t, 2))
    x[h:, 1] += 0.8 * x[:-h, 0]  # node 0 leads node 1 by h steps
    corr = lagged_correlations(x, h)

    gain = predictor_gain(np.diag(corr[2 * h]), corr[2 * h], corr[h])

    y, own, other = x[h:, 1], x[:-h, 1], x[:-h, 0]

    def r2(*cols: np.ndarray) -> float:
        design = np.column_stack([np.ones_like(y), *cols])
        resid = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
        return 1 - resid.var() / y.var()

    assert gain[0, 1] == pytest.approx(r2(own, other) - r2(own), abs=1e-3)
    assert gain[0, 1] > 0.3
    assert abs(gain[1, 0]) < 0.01
    assert np.isnan(gain[0, 0])


def test_held_out_best_chooses_on_one_matrix_and_scores_on_the_other():
    select = np.array([[np.nan, 0.9, 0.1], [0.2, np.nan, 0.5], [0.3, 0.1, np.nan]])
    evaluate = np.array([[np.nan, 0.4, 0.0], [0.1, np.nan, 0.6], [0.0, 0.2, np.nan]])
    allowed = np.array(
        [[False, True, True], [True, False, True], [False, False, False]]
    )

    index, value = held_out_best(select, evaluate, allowed)

    assert index.tolist() == [1, 0, 1]
    assert value.tolist() == [0.1, 0.4, 0.6]


def test_held_out_best_reports_columns_without_candidates():
    index, value = held_out_best(
        np.ones((2, 2)), np.ones((2, 2)), np.zeros((2, 2), bool)
    )

    assert index.tolist() == [-1, -1]
    assert np.isnan(value).all()


def test_pair_sectors_follow_the_wind():
    # East wind everywhere: air passes B (east), then A, then C (west).
    lat = np.array([0.0, 0.0, 0.0])
    lon = np.array([0.0, 1.0, -1.0])
    wind_from = np.array([90.0, 90.0, np.nan])

    upstream, downstream = pair_sectors(lat, lon, wind_from, half_angle_deg=45.0)

    assert np.argwhere(upstream).tolist() == [[1, 0]]  # B is upstream of A
    assert np.argwhere(downstream).tolist() == [[0, 1], [2, 0], [2, 1]]


def test_peak_lag_finds_the_leading_node():
    rng = np.random.default_rng(0)
    driver = rng.standard_normal(500)
    x = np.column_stack([driver, np.roll(driver, 3)])  # node 1 follows node 0 by 3 h
    x[:3, 1] = np.nan

    lag, value = peak_lag(lagged_correlations(x, 5), 5)

    assert lag[0, 1] == 3
    assert lag[1, 0] == -3
    assert value[0, 1] == pytest.approx(1.0)
