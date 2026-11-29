import numpy as np
import polars as pl
import pytest

from scripts.eda.structure import (
    angle_difference_deg,
    autocorrelation,
    bearing_deg,
    circular_mean_deg,
    lagged_correlations,
    moving_average,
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
