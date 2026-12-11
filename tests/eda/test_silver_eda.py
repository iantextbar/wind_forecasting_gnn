"""Silver EDA queries: calendar keys, consistency checks, wind roses, agreement."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import polars as pl
import pytest

from scripts.eda import silver as se

UTC_US = pl.Datetime("us", "UTC")


def _times(*stamps: datetime) -> pl.Series:
    return pl.Series(se.TIME, [s.replace(tzinfo=UTC) for s in stamps], dtype=UTC_US)


def test_split_bounds_follow_interval_start_in_local_time():
    # Local 2024-10-31 23:00–24:00 ends at 2024-11-01 03:00 UTC: last train hour.
    frame = pl.DataFrame(
        {
            se.TIME: _times(
                datetime(2024, 11, 1, 3),
                datetime(2024, 11, 1, 4),
                datetime(2025, 11, 1, 3),
                datetime(2025, 11, 1, 4),
                datetime(2026, 11, 1, 3),
            )
        }
    )

    out = se.with_calendar(frame.lazy()).collect()

    assert out["split"].to_list() == [
        "train",
        "validation",
        "validation",
        "test",
        "test",
    ]
    # The hour ending 03:00 UTC starts at 23:00 local on the previous day.
    assert out["hour"].to_list()[0] == 23
    assert out["month"].to_list()[0] == 10
    assert out["season"].to_list()[0] == "SON"


def test_consistency_counts_flag_each_broken_expectation():
    t = _times(*[datetime(2022, 1, 1, h) for h in range(1, 6)])
    frame = pl.DataFrame(
        {
            se.TIME: t,
            "members_expected": [1, 1, 2, 1, 1],
            "members_valid": [1, 1, 1, 1, 1],
            "input_capacity_factor": [0.5, 0.5, 0.3, 0.6, None],
            "target_capacity_factor": [0.5, 0.4, 0.5, None, 0.2],
            "target_capacity_factor_train": [0.5, 0.4, 0.5, 0.5, None],
            "limited_share": [0.0, 0.0, 0.0, 1.0, 0.5],
        }
    )

    out = se.consistency_counts(frame.lazy()).row(0, named=True)

    assert out["input_and_target"] == 3
    assert out["input_ne_target"] == 2  # hours 2 and 3
    assert out["input_ne_target_all_valid"] == 1  # hour 2 only: hour 3 lacks a member
    assert out["target_without_train_target"] == 1  # hour 5
    assert out["target_while_limited"] == 1  # hour 5
    assert out["train_target_below_input_all_valid"] == 2  # hours 2 and 4
    assert out["target_ne_train_target"] == 0


def test_rose_sectors_use_the_direction_the_wind_comes_from():
    t = _times(*[datetime(2022, 1, 1, h) for h in range(1, 5)])
    frame = pl.DataFrame(
        {
            se.TIME: t,
            "region": ["Nordeste"] * 4,
            # From north (blowing south), east, south-east, and weakly from west.
            "u100": [0.0, -8.0, -5.0, 1.0],
            "v100": [-5.0, 0.0, 5.0, 0.0],
        }
    )

    out = se.rose_counts(frame.lazy(), sectors=8, speed_edges=[4.0, 8.0]).sort("sector")

    assert out["sector_deg"].to_list() == [0.0, 90.0, 135.0, 270.0]
    # Speeds 5, 8, 7.07, 1 → bins 1, 2, 1, 0.
    assert out["speed_bin"].to_list() == [1, 2, 1, 0]
    assert out["share"].sum() == pytest.approx(1.0)


def test_wind_agreement_pairs_only_matching_group_hours():
    t = _times(*[datetime(2022, 1, 1, h) for h in range(1, 5)])
    measured = pl.DataFrame(
        {
            se.NODE: ["a"] * 4,
            se.GROUP: ["g"] * 4,
            se.TIME: t,
            "wind_ms": [3.0, 4.0, None, 6.0],
        }
    )
    era5 = pl.DataFrame(
        {
            se.GROUP: ["g"] * 3,
            se.TIME: t[:3],
            "u100": [4.0, 5.0, 6.0],
            "v100": [0.0, 0.0, 0.0],
        }
    )

    out = se.wind_agreement(measured.lazy(), era5.lazy())
    overall = out.filter(pl.col("split") == "all").row(0, named=True)

    assert overall["pairs"] == 2  # hour 3 has no measurement, hour 4 no ERA5
    assert overall["r"] == pytest.approx(1.0)
    assert overall["bias_ms"] == pytest.approx(1.0)


def test_group_lifecycles_count_inactive_hours_inside_the_span():
    t = _times(*[datetime(2022, 1, 1, h) for h in range(1, 6)])
    frame = pl.DataFrame(
        {
            se.GROUP: ["g"] * 5,
            se.TIME: t,
            "members_expected": [0, 1, 0, 2, 0],
            "target_capacity_factor": [None, None, None, 0.3, None],
        }
    )

    out = se.group_lifecycles(frame.lazy()).row(0, named=True)

    assert out["active_hours"] == 2
    assert out["inactive_inside"] == 1
    assert out["first_active"] == t[1]
    assert out["first_target"] == t[3]
    assert (out["members_min"], out["members_max"]) == (1, 2)


def test_null_runs_break_at_missing_hours_and_classes_add_up():
    t = _times(*[datetime(2022, 1, 1, h) for h in (1, 2, 3, 4, 6, 7)])
    frame = pl.DataFrame(
        {
            se.GROUP: ["g"] * 6,
            se.TIME: t,
            # Hour 5 is inactive (absent), so hours 4 and 6 are separate runs.
            "input_capacity_factor": [None, None, 0.2, None, None, 0.3],
        }
    )

    runs = se.null_runs(frame, "input_capacity_factor")
    classes = se.run_classes(runs, [("short", 1), ("long", 99)])

    assert runs["hours"].to_list() == [2, 1, 1]
    assert classes["runs"].to_list() == [2, 1]
    assert classes["null_hours"].sum() == 4


def test_limited_persistence_needs_the_same_group_h_hours_later():
    t = _times(*[datetime(2022, 1, 1, h) for h in (1, 2, 3)])
    frame = pl.DataFrame(
        {
            se.GROUP: ["a", "a", "b"],
            se.TIME: t,
            "limited_share": [0.5, 1.0, 0.0],
        }
    )

    out = se.limited_persistence(frame, [1])

    # Only a@1 → a@2 pairs; a@2 → b@3 crosses groups.
    assert out["pairs"].sum() == 1
    assert out.filter(pl.col("now"))["p_limited_later"].item() == 1.0


def test_hour_of_half_hour_maps_both_halves_to_the_hour_label():
    frame = pl.DataFrame(
        {se.TIME: _times(datetime(2022, 1, 1, 0, 30), datetime(2022, 1, 1, 1, 0))}
    )

    out = frame.select(se.hour_of_half_hour())

    assert out[se.TIME].to_list() == _times(*[datetime(2022, 1, 1, 1)] * 2).to_list()


def test_target_null_reasons_count_each_hour_once_under_its_first_reason():
    t = _times(*[datetime(2022, 1, 1, h) for h in range(1, 8)])
    frame = pl.DataFrame(
        {
            se.GROUP: ["g"] * 7,
            se.TIME: t,
            # inactive, present, row missing, masked and limited, limited, other x2
            "members_expected": [0, 2, 2, 2, 2, 2, 2],
            "members_published": [0, 2, 1, 2, 2, 2, 2],
            "members_valid": [0, 2, 1, 1, 2, 2, 2],
            "limited_share": [None, 0.0, 0.0, 0.5, 1.0, 0.0, None],
            "target_capacity_factor": [None, 0.4, None, None, None, None, None],
            "target_capacity_factor_train": [None, 0.4, None, None, 0.7, None, None],
        }
    )

    out = se.target_null_reasons(frame.lazy(), ["split"])
    hours = {(r["target"], r["reason"]): r["hours"] for r in out.iter_rows(named=True)}

    main, train = "target_capacity_factor", "target_capacity_factor_train"
    assert hours == {
        (main, "present"): 1,
        (main, "member row missing"): 1,
        (main, "member masked (D-032)"): 1,
        (main, "limited"): 1,
        (main, "other"): 2,
        (train, "present"): 2,
        (train, "member row missing"): 1,
        (train, "member masked (D-032)"): 1,
        (train, "other"): 2,
    }
    # Inactive hour excluded; shares sum to 1 per target.
    assert (
        out.group_by("target").agg(pl.col("share").sum())["share"].to_list()
        == [pytest.approx(1.0)] * 2
    )


def test_plant_hourly_wind_uses_valid_readings_and_the_hour_that_holds_them():
    from scripts.silver.config import SilverConfig

    config = SilverConfig()
    # ONS local 2022-01-01 00:00 and 00:30 (UTC 03:00–04:00) form the hour ending
    # 04:00 UTC; 01:00 local starts the next one.
    detail = pl.DataFrame(
        {
            se.PLANT: ["p1", "p1", "p1", "p2"],
            se.CONJUNTO: ["CJU_X", "CJU_X", "CJU_X", None],
            se.ONS_TIME: [
                datetime(2022, 1, 1, 0, 0),
                datetime(2022, 1, 1, 0, 30),
                datetime(2022, 1, 1, 1, 0),
                datetime(2022, 1, 1, 0, 0),
            ],
            "val_ventoverificado": [6.0, 8.0, 99.0, 5.0],
            # p1's last reading is flagged valid but implausible; p2's is flagged.
            "flg_dadoventoinvalido": [0, 0, 0, 1],
        }
    )

    out = se.plant_hourly_wind(detail.lazy(), config).collect()

    assert out.rows() == [
        ("p1", "CJU_X", datetime(2022, 1, 1, 4, tzinfo=UTC), 7.0),
    ]


def test_pair_stats_rebuild_pearson_r_from_monthly_sums():
    x = [3.0, 5.0, 7.0, 6.0, 9.0, 4.0]
    y = [4.0, 5.5, 8.0, 6.0, 10.0, 5.0]
    frame = pl.DataFrame({"k": ["a"] * 6, "x": x, "y": y, "half": [0] * 3 + [1] * 3})
    sums = frame.group_by("k", "half").agg(
        pl.len().alias("n"),
        pl.col("x").sum().alias("sx"),
        pl.col("y").sum().alias("sy"),
        (pl.col("x") ** 2).sum().alias("sxx"),
        (pl.col("y") ** 2).sum().alias("syy"),
        (pl.col("x") * pl.col("y")).sum().alias("sxy"),
    )

    out = se.pair_stats(sums, ["k"]).row(0, named=True)

    assert out["pairs"] == 6
    assert out["r"] == pytest.approx(frame.select(pl.corr("x", "y")).item())
    assert out["bias_ms"] == pytest.approx(sum(y) / 6 - sum(x) / 6)

    # A dead sensor: measured wind constant, so r is undefined (null, not NaN).
    dead = sums.with_columns(sx=pl.lit(0.0), sxx=pl.lit(0.0), sxy=pl.lit(0.0))
    assert se.pair_stats(dead, ["k"])["r"].item() is None


def test_input_target_gaps_separate_partial_inputs_from_limited_hours():
    t = _times(*[datetime(2022, 1, 1, h) for h in range(1, 6)])
    frame = pl.DataFrame(
        {
            se.GROUP: ["g"] * 5,
            se.TIME: t,
            "members_expected": [2, 2, 2, 2, 0],
            "members_valid": [2, 2, 1, 0, 0],
            "limited_share": [0.0, 1.0, 0.0, 0.0, None],
            "input_capacity_factor": [0.4, 0.3, 0.5, None, None],
            "target_capacity_factor": [0.4, None, None, None, None],
            "target_capacity_factor_train": [0.4, 0.6, None, None, None],
        }
    )

    out = {
        r["class"]: r for r in se.input_target_gaps(frame.lazy()).iter_rows(named=True)
    }

    assert set(out) == set(se.INPUT_TARGET_CLASSES)  # inactive hour left out
    assert out["all valid, unlimited"]["gap_differs"] == 0
    assert out["all valid, limited"]["gap_mean"] == pytest.approx(0.3)
    assert out["partial input"]["both"] == 0
    assert out["no valid member"]["input_present"] == 0


def test_causal_mask_differences_count_each_direction():
    t = _times(*[datetime(2022, 1, 1, h) for h in range(1, 5)])
    frame = pl.DataFrame(
        {
            se.NODE: ["n"] * 4,
            se.TIME: t,
            "row_present": [True, True, True, False],
            # Hour 1: first hour of a stuck run (decided form only).
            "stuck_value": [True, False, False, False],
            "stuck_value_causal": [False, False, False, False],
            # Hour 2: above the capacity published so far, covered later.
            "above_capacity": [False, False, False, False],
            "above_capacity_causal": [False, True, False, True],
            "target_valid": [False, True, True, False],
            "input_valid": [True, False, True, False],
        }
    )

    out = se.causal_mask_differences(frame.lazy()).row(0, named=True)

    assert out["published_node_hours"] == 3  # missing row left out
    assert out["stuck_value_target_only"] == 1
    assert out["above_capacity_input_only"] == 1
    assert out["input_masked_target_kept"] == 1
    assert out["target_masked_input_kept"] == 1


def test_plant_positions_weight_operating_turbines_and_measure_to_group_centre():
    plants = pl.DataFrame(
        {"plant": ["p1", "p2"], "ceg_key": ["c1", "c2"], se.GROUP: ["g", "g"]}
    )
    turbines = pl.DataFrame(
        {
            "ceg_key": ["c1", "c1", "c1"],
            "operating": [True, True, False],
            "rated_mw": [1.0, 3.0, 5.0],
            "latitude": [0.0, 0.0, 9.0],
            "longitude": [0.0, 0.4, 9.0],
        }
    )
    nodes = pl.DataFrame({se.GROUP: ["g"], "latitude": [0.0], "longitude": [0.0]})

    out = se.plant_positions(plants, turbines, nodes)
    p1, p2 = out.row(0, named=True), out.row(1, named=True)

    # The retired turbine is left out; weights 1 and 3 put the centre at 0.3°.
    assert p1["longitude"] == pytest.approx(0.3)
    assert (p1["turbines"], p1["plant_mw"]) == (2, 4.0)
    # 0.3° of longitude on the equator.
    assert p1["distance_km"] == pytest.approx(33.36, abs=0.01)
    assert p2["latitude"] is None and p2["distance_km"] is None


def test_group_pairs_are_unordered_and_skip_groups_without_position():
    nodes = pl.DataFrame(
        {
            se.GROUP: ["A", "B", "C", "D"],
            "region": ["Nordeste", "Nordeste", "Sul", "Sul"],
            # A–B: 0.1° of latitude ≈ 11.1 km; D has no position.
            "latitude": [-5.0, -5.1, -30.0, None],
            "longitude": [-36.0, -36.0, -51.0, None],
        }
    )

    out = se.group_pairs(nodes)

    # Sorted by distance: B lies 0.1° nearer C than A does.
    assert out.select("group_a", "group_b").rows() == [
        ("A", "B"),
        ("B", "C"),
        ("A", "C"),
    ]
    assert out["distance_km"][0] == pytest.approx(11.12, abs=0.01)


def test_hourly_matrix_fills_every_hour_so_diff_is_hourly():
    frame = pl.DataFrame(
        {
            se.GROUP: ["A", "A", "B"],
            se.TIME: _times(
                datetime(2022, 1, 1, 0),
                datetime(2022, 1, 1, 2),
                datetime(2022, 1, 1, 1),
            ),
            "x": [1.0, 3.0, 5.0],
        }
    )

    out = se.hourly_matrix(frame, "x", ["B", "A", "C"])

    expected = np.array(
        [[np.nan, 1.0, np.nan], [5.0, np.nan, np.nan], [np.nan, 3.0, np.nan]]
    )
    np.testing.assert_array_equal(out, expected)


def test_pairwise_corr_uses_rows_both_columns_share():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(50, 3))
    x[:10, 1] = np.nan  # column 1 starts late
    x[40:, 2] = np.nan

    out = se.pairwise_corr(x, min_count=5)

    both = ~np.isnan(x[:, 1]) & ~np.isnan(x[:, 2])
    assert out[1, 2] == pytest.approx(np.corrcoef(x[both, 1], x[both, 2])[0, 1])
    assert out[0, 0] == pytest.approx(1.0)
    assert np.isnan(se.pairwise_corr(x, min_count=31)[1, 2])  # 30 shared rows


def test_pair_correlations_and_bands():
    pairs = pl.DataFrame(
        {
            "group_a": ["A", "A", "B"],
            "group_b": ["B", "C", "C"],
            "distance_km": [3.0, 8.0, 40.0],
        }
    )
    r = np.array([[1.0, 0.9, 0.8], [0.9, 1.0, 0.4], [0.8, 0.4, 1.0]])

    out = se.pair_correlations(pairs, {"r": r}, ["A", "B", "C"])
    bands = se.correlation_by_distance(out, ["r"], [0, 5, 10, np.inf])
    inner = se.correlation_by_distance(out, ["r"], [0, 5, 10])

    assert out["r"].to_list() == [0.9, 0.8, 0.4]
    assert bands.select("band", "pairs", "r").rows() == [
        ("0–5 km", 1, 0.9),
        ("5–10 km", 1, 0.8),
        ("≥ 10 km", 1, 0.4),
    ]
    assert inner["band"].to_list() == ["0–5 km", "5–10 km"]  # 40 km dropped


def test_linked_components_chain_through_intermediate_groups():
    # A–B and B–C are close, A–C is not: single linkage still joins all three.
    pairs = pl.DataFrame(
        {
            "group_a": ["A", "A", "B"],
            "group_b": ["B", "C", "C"],
            "distance_km": [4.0, 9.0, 5.0],
        }
    )

    out = se.linked_components(["A", "B", "C", "D"], pairs, max_km=6.0)

    assert out["component"].to_list() == [0, 0, 0, 1]
