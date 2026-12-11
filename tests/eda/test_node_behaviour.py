"""Node-behaviour EDA: capacity steps, power curves, ratios, event study, runs."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import polars as pl
import pytest

from scripts.eda import node_behaviour as nb
from scripts.silver.time import HOUR


def test_local_days_start_at_local_midnight_of_the_interval_start():
    # 03:00 UTC ends the hour 23:00–24:00 local (UTC−3): still day 0.
    first = datetime(2021, 10, 1, 4, tzinfo=UTC)
    times = pl.datetime_range(first, first + 47 * HOUR, HOUR, eager=True)

    days = nb.local_days(times)

    assert days[0] == 0 and days[23] == 0 and days[24] == 1 and days[-1] == 1


def test_capacity_steps_merge_close_changes_and_classify_them():
    capacity = np.zeros((300, 2))
    capacity[10:, 0] = 100.0  # group starts
    capacity[100:, 0] = 120.0  # +20 ...
    capacity[150:, 0] = 130.0  # ... +10 within 72 h: one event of +30
    # Group 1: a reorganization blip (−50 then +50 hours later) nets to zero.
    capacity[:, 1] = 50.0
    capacity[200:205, 1] = 0.0

    steps = nb.capacity_steps(capacity, merge_hours=72, min_mw=1.0)

    assert steps.height == 2
    start, increase = steps.rows(named=True)
    assert (start["kind"], start["start"], start["delta_mw"]) == ("start", 10, 100.0)
    assert (increase["start"], increase["end"]) == (100, 150)
    assert increase["delta_mw"] == pytest.approx(30.0)
    assert increase["share"] == pytest.approx(30 / 130)


def test_near_steps_marks_the_window_around_each_step():
    steps = pl.DataFrame({"column": [1], "start": [5], "end": [6]})

    out = nb.near_steps(steps, (12, 2), before=2, after=3)

    assert not out[:, 0].any()
    np.testing.assert_array_equal(np.nonzero(out[:, 1])[0], [3, 4, 5, 6, 7, 8])


def test_speed_bins_clip_at_the_top_and_mark_missing():
    speed = np.array([[0.2, 3.7, np.nan, 25.0]]).T

    bins, n_bins = nb.speed_bins(speed, bin_ms=0.5, top_ms=4.0)

    assert n_bins == 8
    np.testing.assert_array_equal(bins[:, 0], [0, 7, -1, 7])


def test_binned_curve_interpolates_thin_bins():
    bins = np.array([0, 0, 2, 2, 1])
    values = np.array([0.0, 0.2, 0.6, 0.8, 5.0])  # bin 1 has one hour only

    curve = nb.binned_curve(values, bins, n_bins=4, min_hours=2)

    np.testing.assert_allclose(curve, [0.1, 0.4, 0.7, 0.7])


def test_curve_values_reads_each_columns_curve():
    curves = np.array([[0.0, 1.0], [0.5, 2.0]])
    bins = np.array([[0, 1], [1, -1]])

    out = nb.curve_values(curves, bins)

    np.testing.assert_allclose(out, [[0.0, 2.0], [0.5, np.nan]])


def _sums() -> nb.PeriodSums:
    # Three groups in one region, one hour per period. Group 0 delivers half of
    # its curve in period 1; groups 1 and 2 deliver what their curves expect.
    target = np.array([[0.4, 0.4, 0.4], [0.2, 0.4, 0.4]])
    expected = np.full((2, 3), 0.4)
    exclude = np.zeros((2, 3), dtype=bool)
    return nb.period_sums(
        target, expected, exclude, np.zeros(3, dtype=int), np.array([0, 1]), 2
    )


def test_period_sums_control_leaves_the_group_out():
    sums = _sums()

    # Group 1's control is groups 0 and 2: in period 1, (0.2 + 0.4) / 0.8.
    assert sums.control_target[1, 1] == pytest.approx(0.6)
    assert sums.control_expected[1, 1] == pytest.approx(0.8)
    adjusted = sums.adjusted()
    assert adjusted[1, 0] == pytest.approx(0.5)  # control (groups 1, 2) delivers 1.0
    assert adjusted[0, 0] == pytest.approx(1.0)


def test_period_sums_excluded_groups_are_not_controls():
    target = np.array([[0.4, 0.1, 0.4]])
    expected = np.full((1, 3), 0.4)
    exclude = np.array([[False, True, False]])

    sums = nb.period_sums(
        target, expected, exclude, np.zeros(3, dtype=int), np.array([0]), 1
    )

    # Group 0's control is group 2 alone.
    assert sums.control_target[0, 0] == pytest.approx(0.4)


def test_window_returns_raw_and_control_ratio():
    raw, ctrl, hours = _sums().window(0, 0, 2)

    assert raw == pytest.approx(0.6 / 0.8)
    assert ctrl == pytest.approx(1.0)
    assert hours == 2


def test_event_design_weights_by_the_new_share_and_bins_weeks():
    steps = pl.DataFrame({"column": [0], "delta_mw": [20.0]})
    day_capacity = np.full((40, 1), 100.0)

    x = nb.event_design(steps, day_capacity, np.array([14]), pre_weeks=1, post_weeks=2)

    assert x.shape == (40, 1, 4)
    assert x[6, 0].sum() == 0  # more than one week before
    assert x[7, 0, 0] == pytest.approx(0.2)  # week −1
    assert x[14, 0, 1] == pytest.approx(0.2)  # week 0
    assert x[27, 0, 2] == pytest.approx(0.2)  # week 1
    assert x[28, 0, 3] == pytest.approx(0.2) and x[39, 0, 3] == pytest.approx(0.2)


def test_event_study_recovers_a_known_sag():
    # Ratio = 1 + β·share in week 0 after each step, β = −0.6, plus a group level.
    rng = np.random.default_rng(1)
    n_days, n_groups = 200, 6
    steps = pl.DataFrame(
        {"column": list(range(n_groups)), "delta_mw": [10.0] * n_groups}
    )
    step_days = np.array([60, 80, 100, 120, 70, 90])
    day_capacity = np.full((n_days, n_groups), 50.0)
    x = nb.event_design(steps, day_capacity, step_days, pre_weeks=1, post_weeks=2)
    level = rng.normal(1, 0.05, n_groups)
    y = level + x @ np.array([0.0, -0.6, 0.0, 0.0]) + rng.normal(0, 0.005, (200, 6))

    study = nb.event_study(
        y, np.ones_like(y), x, range(n_groups), n_boot=50, seed=0, interval=0.9
    )

    assert study.coef[1] == pytest.approx(-0.6, abs=0.02)
    assert abs(study.coef[0]) < 0.02 and abs(study.coef[3]) < 0.02
    assert study.low[1] <= study.coef[1] <= study.high[1]
    assert study.groups == n_groups


def test_window_outcomes_and_sag_summary():
    # One group, one hour per day; ratio 1 before day 14, 0.8 in its first week
    # after, 1 again later. Control groups deliver their curve.
    n_days = 42
    target = np.full((n_days, 3), 0.5)
    target[14:21, 0] = 0.4
    expected = np.full((n_days, 3), 0.5)
    sums = nb.period_sums(
        target,
        expected,
        np.zeros_like(target, dtype=bool),
        np.zeros(3, dtype=int),
        np.arange(n_days),
        n_days,
    )

    before, weekly = nb.window_outcomes(
        sums, [(0, 14)], before_days=14, after_weeks=3, min_hours=1
    )
    summary = nb.sag_summary(
        before, weekly, np.array([0.25]), sag_weeks=1, recovered_fraction=0.25
    )

    np.testing.assert_allclose(weekly[0], [0.8, 1.0, 1.0])
    row = summary.row(0, named=True)
    assert row["deficit"] == pytest.approx(0.2)
    assert row["missing"] == pytest.approx(0.8)
    assert row["weeks_to_recover"] == 1


def test_level_shift_is_adjusted_by_the_regional_control():
    # Group 0 delivers 20% less after hour 100; the control (group 1) 10% less.
    n = 200
    bins = np.tile(np.arange(4), n // 4)[:, None].repeat(2, axis=1)
    base = np.array([0.1, 0.3, 0.5, 0.7])[bins]
    target = base.copy()
    target[100:, 0] *= 0.8
    target[100:, 1] *= 0.9
    band_of_bin = np.array([0, 0, 1, 1])

    shift = nb.level_shift(
        target,
        bins,
        4,
        np.zeros(2, dtype=int),
        np.zeros((n, 2), dtype=bool),
        column=0,
        before=(0, 100),
        after=(100, 200),
        band_of_bin=band_of_bin,
        n_bands=2,
        min_hours=10,
    )

    np.testing.assert_allclose(shift, [0.8 / 0.9 - 1] * 3)


def test_level_shift_none_when_a_window_is_too_short():
    target = np.full((50, 1), 0.5)
    bins = np.zeros((50, 1), dtype=int)

    shift = nb.level_shift(
        target,
        bins,
        1,
        np.zeros(1, dtype=int),
        np.zeros((50, 1), dtype=bool),
        column=0,
        before=(0, 45),
        after=(45, 50),
        band_of_bin=np.array([0]),
        n_bands=1,
        min_hours=10,
    )

    assert shift is None


def test_low_runs_bridge_short_unknown_gaps_only():
    state = np.array([1, 1, -1, 1, 0, 1, -1, -1, 1, 1])

    assert nb.low_runs(state, min_low_days=3, max_bridge=1) == [(0, 3, 3)]
    assert nb.low_runs(state, min_low_days=2, max_bridge=2) == [
        (0, 3, 3),
        (5, 9, 3),
    ]


def test_day_states_mark_unusable_days():
    adjusted = np.array([[0.5], [0.9], [np.nan]])
    usable = np.array([[True], [True], [False]])

    np.testing.assert_array_equal(
        nb.day_states(adjusted, usable, 0.7)[:, 0], [1, 0, -1]
    )


def test_all_runs_reports_span():
    state = np.array([[1, 1, -1, 1, 0]]).T

    out = nb.all_runs(state, min_low_days=3, max_bridge=1)

    assert out.row(0, named=True) == {
        "column": 0,
        "first_day": 0,
        "last_day": 3,
        "low_days": 3,
        "span_days": 4,
    }


def test_residual_by_hour_bias_and_r2():
    hour = np.array([0, 0, 0, 1, 1, 1])
    target = np.array([[0.2], [0.4], [0.6], [0.2], [0.4], [0.6]])
    expected = np.array([[0.2], [0.4], [0.6], [0.3], [0.5], [0.7]])

    out = nb.residual_by_hour(target, expected, hour)

    assert out["bias"][0, 0] == pytest.approx(0.0)
    assert out["bias"][1, 0] == pytest.approx(-0.1)
    assert out["r2"][0, 0] == pytest.approx(1.0)
    # Hour 1: SSE 0.03, SST 0.08.
    assert out["r2"][1, 0] == pytest.approx(1 - 0.03 / 0.08)
    assert np.isnan(out["bias"][2, 0]) and out["hours"][2, 0] == 0


def test_plant_join_lags_picks_the_nearest_join():
    first = datetime(2022, 1, 1, tzinfo=UTC)
    times = pl.datetime_range(first, first + 999 * HOUR, HOUR, eager=True)
    steps = pl.DataFrame({"column": [0], "start": [480]})  # day 20
    nodes = pl.DataFrame({"stable_group": ["G"]})
    plants = pl.DataFrame(
        {
            "stable_group": ["G", "G"],
            "first_time": [first, first + 18 * 24 * HOUR],
        }
    )

    out = nb.plant_join_lags(steps, plants, nodes, times)

    assert out["lag_days"].item() == pytest.approx(-2.0)


def test_day_last_takes_each_days_last_hour():
    x = np.arange(6.0)[:, None]

    out = nb.day_last(x, np.array([0, 0, 0, 1, 1, 2]))

    np.testing.assert_array_equal(out[:, 0], [2.0, 4.0, 5.0])


def _times(hours: int) -> pl.Series:
    first = datetime(2022, 1, 1, 4, tzinfo=UTC)  # local midnight (UTC−3)
    return pl.datetime_range(first, first + (hours - 1) * HOUR, HOUR, eager=True)


def test_local_months_index_and_labels():
    times = pl.Series(
        [datetime(2022, 2, 1, 3, tzinfo=UTC), datetime(2022, 2, 1, 4, tzinfo=UTC)]
    )

    index, labels = nb.local_months(times)

    # 03:00 UTC ends 23:00–24:00 local on 31 January.
    assert labels == ["2022-01", "2022-02"]
    np.testing.assert_array_equal(index, [0, 1])


def test_fitted_curve_ignores_hours_outside_the_fit():
    speed = np.array([[1.0], [1.0], [1.0], [1.0]])
    target = np.array([[0.2], [0.2], [0.9], [np.nan]])
    away = np.array([[True], [True], [False], [True]])

    fit, bins, n_bins = nb.fitted_curve(target, speed, away, min_hours=1)

    np.testing.assert_allclose(fit[:, 0], [0.2] * 4)
    assert n_bins == 32 and bins[0, 0] == 2


def test_run_details_reports_masks_and_curtailment_inside_the_run():
    times = _times(72)
    target = np.full((72, 1), 0.3)
    target[30:36, 0] = np.nan
    data = nb.TrainData(
        times=times,
        nodes=pl.DataFrame({"stable_group": ["G"]}),
        target=target,
        main=target.copy(),
        limited=np.full((72, 1), 0.5),
        speed=np.full((72, 1), 8.0),
        capacity=np.full((72, 1), 10.0),
        hour=np.tile(np.arange(24), 3),
        day=nb.local_days(times),
    )
    runs = pl.DataFrame({"column": [0], "first_day": [1], "last_day": [2]})

    out = nb.run_details(
        runs, data, np.full((3, 1), 0.5), np.array([[False], [True], [False]])
    )

    row = out.row(0, named=True)
    assert row["hours"] == 42 and row["target_null_share"] == pytest.approx(6 / 48)
    assert row["limited_mean"] == pytest.approx(0.5)
    assert row["after_step"] and str(row["first_date"]) == "2022-01-02"


def test_predicted_deficit_uses_only_ramp_weeks():
    design = np.zeros((2, 1, 4))
    design[0, 0] = [0.1, 0.1, 0.1, 0.1]  # one pre week, two ramp weeks, the tail
    coef = np.array([-1.0, -0.5, -0.25, -2.0])

    out = nb.predicted_deficit(design, coef, pre_weeks=1)

    assert out[0, 0] == pytest.approx(0.075) and out[1, 0] == 0


def test_daily_ratios_find_a_group_below_its_curve():
    times = _times(24 * 20)
    n = len(times)
    speed = np.tile(np.linspace(4, 12, 24), 20)[:, None].repeat(3, axis=1)
    target = np.clip((speed - 3) / 9, 0, 1)
    target[24 * 10 : 24 * 12, 0] *= 0.5  # group 0 at half output on days 10–11
    data = nb.TrainData(
        times=times,
        nodes=pl.DataFrame({"stable_group": ["A", "B", "C"]}),
        target=target,
        main=target,
        limited=np.zeros_like(target),
        speed=speed,
        capacity=np.full_like(target, 10.0),
        hour=np.tile(np.arange(24), 20),
        day=nb.local_days(times),
    )
    steps = nb.capacity_steps(data.capacity)

    out = nb.daily_ratios(target, data, steps, np.zeros(3, dtype=int), 0, 0, 12, 0.05)

    assert out.ratio.shape == (20, 3) and n == 480
    assert out.ratio[10, 0] < 0.6 and out.ratio[3, 0] == pytest.approx(1.0, abs=0.06)
    assert np.all(out.weight[out.usable] > 0)
