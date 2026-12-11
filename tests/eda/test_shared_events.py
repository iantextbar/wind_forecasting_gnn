"""Shared curtailment and simultaneous input gaps: queries on small synthetic data."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from scripts.eda import shared_events as ev
from scripts.silver.nodes import GROUP, NODE
from scripts.silver.time import TIME

UTC_US = pl.Datetime("us", "UTC")
NAN = np.nan


def _t(*stamps: datetime) -> list[datetime]:
    return [s.replace(tzinfo=UTC) for s in stamps]


# --- reading -------------------------------------------------------------------------


def test_reason_by_group_hour_maps_half_hours_to_the_hour_and_sums_members():
    halfhours = pl.DataFrame(
        {
            NODE: ["a1", "a1", "a2", "b", "b", "a1"],
            # 10:30 and 11:00 belong to the hour labelled 11:00; 11:30 to 12:00.
            TIME: _t(
                datetime(2022, 1, 1, 10, 30),
                datetime(2022, 1, 1, 11),
                datetime(2022, 1, 1, 11),
                datetime(2022, 1, 1, 11, 30),
                datetime(2022, 1, 1, 12),
                datetime(2030, 1, 1, 1),  # after the end: dropped
            ),
            "limited": [True, True, True, False, True, True],
            "reason": ["CNF", "ENE", "CNF", None, "REL", "CNF"],
        },
        schema_overrides={TIME: UTC_US},
    )
    members = pl.DataFrame({NODE: ["a1", "a2", "b"], GROUP: ["A", "A", "B"]})

    out = ev.reason_by_group_hour(
        halfhours.lazy(), members.lazy(), datetime(2025, 1, 1, tzinfo=UTC)
    )

    assert out.rows() == [
        ("A", datetime(2022, 1, 1, 11, tzinfo=UTC), "CNF", 2),
        ("A", datetime(2022, 1, 1, 11, tzinfo=UTC), "ENE", 1),
        ("B", datetime(2022, 1, 1, 12, tzinfo=UTC), "REL", 1),
    ]


def test_dominant_reason_takes_the_majority_then_the_fixed_order():
    t = datetime(2022, 1, 1, 1, tzinfo=UTC)
    reasons = pl.DataFrame(
        {
            GROUP: ["A", "A", "B", "B", "C"],
            TIME: [t] * 5,
            "reason": ["ENE", "CNF", "REL", "ENE", "XYZ"],
            "halfhours": [2, 1, 1, 1, 2],
        },
        schema_overrides={TIME: UTC_US},
    )

    out = ev.dominant_reason(reasons).sort(GROUP)

    assert out["reason"].to_list() == ["ENE", "ENE", "XYZ"]
    assert out["reason_code"].to_list() == [2, 2, None]


def test_unknown_curtailment_hours_lists_each_group_hour_once():
    t1, t2 = _t(datetime(2022, 1, 1, 1), datetime(2022, 1, 1, 2))
    node_hours = pl.DataFrame(
        {
            NODE: ["a1", "a2", "a1", "b"],
            TIME: [t1, t1, t2, t1],
            "curtailment_known": [False, False, True, True],
        },
        schema_overrides={TIME: UTC_US},
    )
    members = pl.DataFrame({NODE: ["a1", "a2", "b"], GROUP: ["A", "A", "B"]})

    out = ev.unknown_curtailment_hours(
        node_hours.lazy(), members.lazy(), datetime(2025, 1, 1, tzinfo=UTC)
    )

    assert out.rows() == [("A", t1)]


def test_reason_shares_divide_by_limited_and_by_known_half_hours():
    t = _t(*[datetime(2022, 1, 1, 1) + timedelta(minutes=30 * k) for k in range(5)])
    halfhours = pl.DataFrame(
        {
            TIME: t,
            "limited": [True, True, True, False, None],
            "reason": ["CNF", "CNF", "ENE", None, None],
        },
        schema_overrides={TIME: UTC_US},
    )

    out = ev.reason_shares(halfhours.lazy())

    assert out["reason"].to_list() == ["CNF", "ENE"]
    assert out["share_of_limited"].to_list() == pytest.approx([2 / 3, 1 / 3])
    assert out["share_of_known"].to_list() == pytest.approx([2 / 4, 1 / 4])
    assert set(out["split"]) == {"train"}


# --- matrices ------------------------------------------------------------------------


def test_limited_indicator_marks_unknown_and_inactive_as_nan():
    share = np.array([[0.0, 0.5, 0.0, NAN, 1.0]])
    unknown = np.array([[False, False, True, False, True]])
    active = np.array([[True, True, True, True, False]])

    out = ev.limited_indicator(share, unknown, active)

    np.testing.assert_array_equal(out, [[0.0, 1.0, NAN, NAN, NAN]])


def test_reason_matrices_split_limits_by_code():
    limited = np.array([[1.0, 1.0, 0.0, NAN, 1.0]])
    codes = np.array([[1.0, 2.0, NAN, NAN, NAN]])

    per_reason = ev.reason_indicators(limited, codes)
    code_matrix = ev.reason_code_matrix(limited, codes)

    np.testing.assert_array_equal(per_reason["CNF"], [[1.0, 0.0, 0.0, NAN, NAN]])
    np.testing.assert_array_equal(per_reason["ENE"], [[0.0, 1.0, 0.0, NAN, NAN]])
    np.testing.assert_array_equal(code_matrix, [[1.0, 2.0, 0.0, NAN, NAN]])


# --- Q1 ------------------------------------------------------------------------------


def test_binary_pair_stats_on_identical_and_independent_columns():
    a = np.array([1, 1, 0, 0, 1, 0, 0, 0], dtype=float)
    b = np.array([1, 0, 1, 0, 1, 0, 1, 0], dtype=float)
    x = np.column_stack([a, a, b])

    out = ev.binary_pair_stats(x, min_count=4)

    assert out["phi"][0, 1] == pytest.approx(1.0)
    assert out["p_given"][0, 1] == pytest.approx(1.0)
    # P(a)=3/8, P(b)=4/8, P(both)=2/8 → lift 4/3; P(b | a) = 2/3.
    assert out["lift"][0, 2] == pytest.approx((2 / 8) / (3 / 8 * 4 / 8))
    assert out["p_given"][0, 2] == pytest.approx(2 / 3)
    assert out["p_given"][2, 0] == pytest.approx(2 / 4)


def test_binary_pair_stats_use_only_shared_hours():
    x = np.array([[1.0, NAN], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]])

    out = ev.binary_pair_stats(x, min_count=4)

    assert out["shared"][0, 1] == 3
    assert np.isnan(out["lift"][0, 1])  # 3 shared hours < min_count


def test_expected_limits_is_the_rate_per_speed_bin_and_hour():
    limited = np.array([[1.0], [0.0], [1.0], [1.0], [NAN]])
    speed = np.array([[10.0], [10.0], [2.0], [12.0], [10.0]])
    hour = np.array([5, 5, 5, 6, 5])

    out = ev.expected_limits(limited, speed, hour, speed_edges=np.array([5.0]))

    # Rows 0 and 1 share (high speed, 5 h): rate 0.5. Row 2 is alone in its cell.
    np.testing.assert_allclose(out[:4, 0], [0.5, 0.5, 1.0, 1.0])
    assert np.isnan(out[4, 0])


def test_cell_rates_per_column_and_shared_keys():
    x = np.array([[1.0, 0.0], [0.0, 0.0], [1.0, NAN], [1.0, 1.0]])
    keys = np.array([[0], [0], [1], [1]])

    out = ev.cell_rates(x, keys)

    np.testing.assert_allclose(out[:, 0], [0.5, 0.5, 1.0, 1.0])
    np.testing.assert_allclose(out[[0, 1, 3], 1], [0.0, 0.0, 1.0])
    assert np.isnan(out[2, 1])


def test_trailing_mean_uses_only_the_past_window():
    x = np.array([[1.0], [0.0], [NAN], [1.0], [1.0], [NAN], [NAN], [NAN]])

    out = ev.trailing_mean(x, window=3)

    np.testing.assert_allclose(
        out[:, 0], [1.0, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0, NAN], equal_nan=True
    )


def test_binned_medians_bins_by_any_column():
    frame = pl.DataFrame(
        {"x": [0.1, 0.15, 0.5, 0.9, 1.5], "y": [1.0, 3.0, 5.0, 7.0, 9.0]}
    )

    out = ev.binned_medians(frame, "x", [0.0, 0.2, 1.0], ["y"])

    assert out["bin"].to_list() == ["0–0.2", "0.2–1"]
    assert out["pairs"].to_list() == [2, 2]
    assert out["y"].to_list() == [2.0, 6.0]


def test_adjacency_same_key_and_neighbour_mean():
    pairs = pl.DataFrame({"i": [0, 0, 1], "j": [1, 2, 2], "distance_km": [10, 60, 40]})
    adj = ev.adjacency(pairs, 3, max_km=50)
    x = np.array([[1.0, 0.0, 1.0], [NAN, 1.0, NAN]])

    out = ev.neighbour_mean(x, adj)

    np.testing.assert_array_equal(
        adj, [[False, True, False], [True, False, True], [False, True, False]]
    )
    np.testing.assert_array_equal(out[0], [0.0, 1.0, 0.0])
    # Hour 1: A's only neighbour B = 1; B's neighbours are both missing.
    np.testing.assert_array_equal(out[1], [1.0, NAN, 1.0])
    np.testing.assert_array_equal(
        ev.same_key(["RN", "RN", "BA"]),
        [[False, True, False], [True, False, False], [False, False, False]],
    )


def test_with_states_and_month_index():
    pairs = pl.DataFrame({"i": [0, 1], "j": [1, 2]})
    nodes = pl.DataFrame({"index": [0, 1, 2], "state": ["RN", "RN", "BA"]})
    # 03:00 UTC on 1 Nov ends the last local October hour (D-038 labels).
    times = pl.Series(
        _t(datetime(2021, 10, 1, 4), datetime(2021, 11, 1, 3), datetime(2021, 11, 1, 4))
    )

    out = ev.with_states(pairs, nodes).sort("i")

    assert out["same_state"].to_list() == [True, False]
    np.testing.assert_array_equal(ev.month_index(times), [0, 0, 1])


# --- predictive tests ----------------------------------------------------------------


def _setup(h: int, rows: int = 10**6) -> ev.PanelSetup:
    return ev.PanelSetup(
        horizon_h=h, own_lags_h=(0, 1), daily_lag_h=24, sample_rows=rows, seed=0
    )


def test_origin_panel_reads_inputs_at_or_before_the_origin():
    t_len = 30
    limited = np.arange(t_len, dtype=float)[:, None] % 2  # 0,1,0,1,…
    limited[5, 0] = NAN
    speed = np.arange(t_len, dtype=float)[:, None]
    hour = np.arange(t_len) % 24
    feature = np.arange(t_len, dtype=float)[:, None] * 10

    panel = ev.origin_panel(
        limited, speed, hour, np.zeros(t_len, int), {"nbr": feature}, _setup(2)
    )

    row = panel.filter(pl.col("speed_origin") == 10).row(0, named=True)
    assert row["target"] == limited[12, 0]
    assert row["own_lag_0"] == limited[10, 0]
    assert row["own_lag_1"] == limited[9, 0]
    assert row["speed_target"] == 12
    assert row["hour_target"] == 12
    assert row["nbr"] == 100  # the feature at the origin, never later
    assert np.isnan(row["own_daily"])  # 12 − 24 < 0
    # Origins need the own limit at t and at t + h, and own lags inside the matrix.
    assert 5 not in panel["speed_origin"].to_list()
    assert 3 not in panel["speed_origin"].to_list()  # target at t + 2 = 5 is NaN
    assert panel["speed_origin"].min() == 1
    assert panel["speed_origin"].max() == t_len - 3


def test_origin_panel_samples_reproducibly():
    limited = (np.random.default_rng(1).random((200, 3)) > 0.5).astype(float)
    speed = np.ones_like(limited)
    args = (limited, speed, np.zeros(200, int), np.zeros(200, int), {})

    a = ev.origin_panel(*args, _setup(1, rows=50))
    b = ev.origin_panel(*args, _setup(1, rows=50))

    assert a.height == 50
    assert a.equals(b)


def test_forecast_gain_finds_an_informative_feature():
    rng = np.random.default_rng(0)
    n = 4000
    signal = rng.random(n) > 0.5
    noise = rng.random(n) > 0.5
    target = np.where(rng.random(n) < 0.9, signal, ~signal).astype(float)
    panel = pl.DataFrame(
        {
            "target": target,
            "noise": noise.astype(float),
            "signal": signal.astype(float),
            "month_index": np.arange(n) // 100,
        }
    )
    setup = ev.BoostSetup(folds=3, max_iter=20, learning_rate=0.1, seed=0)

    out = ev.forecast_gain(
        panel,
        {"base": ["noise"], "with_signal": ["noise", "signal"]},
        categorical=[],
        subsets={"all": pl.lit(True), "signal": pl.col("signal") == 1},
        setup=setup,
    )

    gain = out.filter(pl.col("features") == "with_signal")
    assert (gain["log_loss_gain"] > 0.3).all()
    base = out.filter(pl.col("features") == "base")
    assert base["log_loss_gain"].to_list() == pytest.approx([0.0, 0.0])


def test_conditional_rates_average_the_target():
    panel = pl.DataFrame({"k": [0, 0, 1], "target": [1.0, 0.0, 1.0]})

    out = ev.conditional_rates(panel, ["k"])

    assert out.rows() == [(0, 2, 0.5), (1, 1, 1.0)]


# --- Q2 ------------------------------------------------------------------------------


def test_persistence_by_reason_conditions_on_the_reason_at_the_origin():
    # Column 0: CNF CNF ENE 0; column 1: ENE 0 0 NaN.
    codes = np.array([[1.0, 2.0], [1.0, 0.0], [2.0, 0.0], [0.0, NAN]])

    out = ev.persistence_by_reason(codes, [1])

    cnf = out.filter(pl.col("reason") == "CNF").row(0, named=True)
    assert cnf["pairs"] == 2
    assert cnf["p_limited_later"] == pytest.approx(1.0)  # CNF→CNF, CNF→ENE
    assert cnf["p_same_reason_later"] == pytest.approx(0.5)
    ene = out.filter(pl.col("reason") == "ENE").row(0, named=True)
    assert ene["pairs"] == 2 and ene["p_limited_later"] == pytest.approx(0.0)
    none = out.filter(pl.col("reason") == "none").row(0, named=True)
    assert none["pairs"] == 1  # (row 1, col 1) → row 2; row 2 → NaN dropped


def test_persistence_by_reason_by_origin_hour():
    codes = np.array([[1.0], [1.0], [0.0]])

    out = ev.persistence_by_reason(codes, [1], hour=np.array([7, 8, 9]))

    assert out.select("reason", "hour", "p_limited_later").rows() == [
        ("CNF", 7, 1.0),
        ("CNF", 8, 0.0),
    ]


def test_runs_and_run_cells():
    x = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, NAN], [1.0, 1.0]])

    out = ev.runs(x)
    cells = ev.run_cells(x)

    assert out.rows() == [(0, 0, 2), (0, 3, 1), (1, 1, 1), (1, 3, 1)]
    np.testing.assert_array_equal(
        cells, [[2.0, NAN], [2.0, 1.0], [NAN, NAN], [1.0, 1.0]]
    )


# --- Q3 ------------------------------------------------------------------------------


def test_share_in_crowded_hours_counts_null_group_hours_in_hours_over_threshold():
    null = np.array(
        [
            [1.0, 1.0, 1.0, 0.0],  # 3 of 4 null
            [1.0, 0.0, 0.0, 0.0],  # 1 of 4
            [1.0, NAN, NAN, NAN],  # 1 of 1 active
        ]
    )

    out = ev.share_in_crowded_hours(null, [0.5])

    assert out["hours"].to_list() == [2]
    assert out["share_of_null_group_hours"].to_list() == pytest.approx([4 / 5])


def test_shift_within_active_keeps_counts_and_inactive_cells():
    rng = np.random.default_rng(0)
    null = np.array([[NAN, 1.0], [1.0, 0.0], [0.0, 0.0], [0.0, 1.0]])

    out = ev.shift_within_active(null, rng)

    assert np.isnan(out[0, 0])
    np.testing.assert_array_equal(np.nansum(out, axis=0), np.nansum(null, axis=0))
    np.testing.assert_array_equal(np.isnan(out), np.isnan(null))


def test_synchrony_test_detects_simultaneous_gaps():
    t_len, n = 400, 20
    null = np.zeros((t_len, n))
    null[::40] = 1.0  # every group null in the same 10 hours

    out = ev.synchrony_test(null, [0.5], draws=20, seed=0)

    share = out.filter(pl.col("statistic") == "share_over_0.5").row(0, named=True)
    assert share["observed"] == pytest.approx(1.0)
    assert share["shifted_high"] < 0.5
    dispersion = out.filter(pl.col("statistic") == "dispersion").row(0, named=True)
    assert dispersion["observed"] > dispersion["shifted_high"]


def test_neighbour_coverage_classes():
    adj = np.array(
        [
            [False, True, False, False],
            [True, False, False, False],
            [False, False, False, False],  # group 2 has no neighbour
            [False, False, False, False],
        ]
    )
    adj[3, 1] = True  # group 3's only neighbour is group 1
    null = np.array(
        [
            [1.0, 0.0, 1.0, 1.0],  # 0: B has a value; 2: lonely; 3: B has a value
            [1.0, 1.0, 0.0, NAN],  # 0 and 1 null together
            [1.0, NAN, 0.0, 1.0],  # 0's and 3's neighbour inactive
        ]
    )

    out = ev.neighbour_coverage(null, adj)

    assert out == {
        "null_group_hours": 7,
        "no_neighbour": 1,
        "none_active": 2,
        "all_null": 2,
        "some_value": 2,
    }
