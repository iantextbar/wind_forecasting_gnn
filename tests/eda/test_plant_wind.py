"""Plant wind check: hourly unlimited pairs, binned R², classes and impact counts."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from scripts.eda import plant_wind as pw
from scripts.silver.build import META_FILENAME
from scripts.silver.config import SilverConfig
from scripts.utils.paths import DataPaths

UTC_US = pl.Datetime("us", "UTC")
CONFIG = SilverConfig()
THRESHOLDS = pw.Thresholds(
    measured_good=0.6, era5_good=0.4, fault_margin=0.0, min_wind_sd_ms=0.1
)


def _detail(rows: list[tuple]) -> pl.LazyFrame:
    """Bronze plant detail rows: (plant, conjunto, local start, wind, wind flag,
    output, restricted flag)."""
    frame = pl.DataFrame(
        rows,
        schema={
            pw.PLANT: pl.String,
            pw.CONJUNTO: pl.String,
            pw.ONS_TIME: pl.Datetime("ns"),
            pw.WIND: pl.Float64,
            "flg_dadoventoinvalido": pl.Int32,
            pw.GEN: pl.Float64,
            pw.RESTRICTED: pl.Int32,
        },
        orient="row",
    ).with_columns(pl.lit("Supervisão").alias(pw.WIND_ORIGIN))
    return frame.lazy()


def test_local_months_cover_the_study_period_in_order():
    months = pw.local_months(CONFIG)

    assert months[0] == (datetime(2021, 10, 1), datetime(2021, 11, 1))
    assert months[-1] == (datetime(2026, 10, 1), datetime(2026, 11, 1))
    assert all(a[1] == b[0] for a, b in zip(months, months[1:], strict=False))


def test_month_labels_hold_hours_starting_in_the_local_month():
    window = pw.month_labels(datetime(2022, 1, 1), datetime(2022, 2, 1))
    # Local midnight is 03:00 UTC; the first hour ends one hour later.
    assert window.start == datetime(2022, 1, 1, 4, tzinfo=UTC)
    assert window.end == datetime(2022, 2, 1, 4, tzinfo=UTC)

    labels = pl.DataFrame(
        {pw.TIME: [window.start, window.end - timedelta(hours=1)]},
        schema={pw.TIME: UTC_US},
    )
    assert labels.select(pw.local_month())[pw.MONTH].to_list() == [
        date(2022, 1, 1),
        date(2022, 1, 1),
    ]


def test_plant_hours_keep_whole_unlimited_hours_with_output():
    t0 = datetime(2022, 1, 1, 10, 0)
    half = timedelta(minutes=30)
    rows = [
        # Hour 1: both halves unlimited, one wind reading flagged invalid.
        ("P1", "CJU_A", t0, 8.0, 0, 10.0, 0),
        ("P1", "CJU_A", t0 + half, 50.0, 0, 12.0, 0),
        # Hour 2: second half limited -> dropped.
        ("P1", "CJU_A", t0 + 2 * half, 7.0, 0, 9.0, 0),
        ("P1", "CJU_A", t0 + 3 * half, 7.0, 0, 9.0, 1),
        # Hour 3: one half only -> dropped.
        ("P1", "CJU_A", t0 + 4 * half, 7.0, 0, 9.0, 0),
        # Hour 4: no valid wind but kept (wind null); negative output set to 0.
        ("P2", None, t0, 6.0, 1, -1.0, 0),
        ("P2", None, t0 + half, 6.0, 1, -1.0, 0),
    ]

    out = pw.plant_hours(_detail(rows), CONFIG).collect().sort(pw.PLANT, pw.TIME)

    assert out.height == 2
    first = out.row(0, named=True)
    # 10:00 local = 13:00 UTC; the hour ends at 14:00 UTC.
    assert first[pw.TIME] == datetime(2022, 1, 1, 14, tzinfo=UTC)
    assert first[pw.NODE] == "CJU_A"
    # 50 m/s fails silver's 40 m/s plausibility limit.
    assert first["wind_ms"] == pytest.approx(8.0)
    assert first["wind_readings"] == 1
    assert first["output_mw"] == pytest.approx(11.0)
    second = out.row(1, named=True)
    assert second[pw.NODE] == "P2"
    assert second["wind_ms"] is None
    assert second["output_mw"] == 0.0


def _pairs(wind: np.ndarray, era5: np.ndarray, output: np.ndarray) -> pl.DataFrame:
    n = len(wind)
    return pl.DataFrame(
        {
            pw.PLANT: ["P"] * n,
            pw.NODE: ["N"] * n,
            pw.GROUP: ["G"] * n,
            pw.MONTH: [date(2022, 1, 1)] * n,
            "split": ["train"] * n,
            "wind_ms": wind,
            "era5_ms": era5,
            "output_mw": output,
            "agent_share": [0.0] * n,
        }
    )


def test_binned_r2_is_one_for_a_curve_and_near_zero_for_noise():
    rng = np.random.default_rng(0)
    wind = rng.uniform(0, 15, 2000).round()  # whole m/s: one value per bin
    era5 = rng.uniform(0, 15, 2000)  # unrelated to output
    output = wind**2

    sums = pw.bin_sums(_pairs(wind, era5, output))
    fit = pw.binned_r2(sums, pw.PLANT_KEYS).row(0, named=True)

    assert fit["hours"] == 2000
    assert fit["r2_measured"] == pytest.approx(1.0)
    assert fit["r2_era5"] < 0.02


def test_binned_r2_pools_months_exactly():
    rng = np.random.default_rng(1)
    wind = rng.uniform(0, 15, 1000)
    output = wind**2 + rng.normal(0, 5, 1000)
    pairs = _pairs(wind, wind, output)
    split = pairs.with_columns(
        pl.when(pl.int_range(pl.len()) < 500)
        .then(pl.lit(date(2022, 1, 1)))
        .otherwise(pl.lit(date(2022, 2, 1)))
        .alias(pw.MONTH)
    )

    whole = pw.binned_r2(pw.bin_sums(pairs), pw.PLANT_KEYS)["r2_measured"].item()
    pooled = pw.binned_r2(pw.bin_sums(split), pw.PLANT_KEYS)["r2_measured"].item()

    assert pooled == pytest.approx(whole)


def test_rows_without_wind_or_era5_are_left_out_of_both_fits():
    pairs = _pairs(
        np.array([1.0, 2.0, np.nan, 4.0]),
        np.array([1.0, np.nan, 3.0, 4.0]),
        np.array([1.0, 2.0, 3.0, 4.0]),
    ).with_columns(pl.col("wind_ms", "era5_ms").fill_nan(None))

    stats = pw.month_stats(pairs).row(0, named=True)
    sums = pw.bin_sums(pairs)

    assert stats["hours_unlimited"] == 4
    assert stats["hours_paired"] == 2
    assert sums.filter(pl.col("source") == "era5")["n"].sum() == 2


def test_pooled_wind_rebuilds_mean_spread_and_bias():
    wind = np.array([4.0, 6.0, 8.0, 10.0])
    pairs = _pairs(wind, wind - 1.0, wind)

    out = pw.pooled_wind(pw.month_stats(pairs), pw.PLANT_KEYS).row(0, named=True)

    assert out["wind_mean_ms"] == pytest.approx(7.0)
    assert out["wind_sd_ms"] == pytest.approx(np.std(wind))
    assert out["bias_ms"] == pytest.approx(-1.0)


@pytest.mark.parametrize(
    ("r2_measured", "r2_era5", "wind_sd_ms", "expected"),
    [
        (0.9, 0.6, 2.0, pw.FINE),
        (0.9, 0.2, 2.0, pw.SITE),
        (0.2, 0.6, 2.0, pw.FAULTY),
        (0.9, 0.6, 0.0, pw.FAULTY),  # constant reading
        (0.3, 0.2, 2.0, pw.UNEXPLAINED),
        (0.95, 0.97, 2.0, pw.FINE),  # ERA5 better, but own fit is good
    ],
)
def test_classify(r2_measured, r2_era5, wind_sd_ms, expected):
    frame = pl.DataFrame(
        {"r2_measured": [r2_measured], "r2_era5": [r2_era5], "wind_sd_ms": [wind_sd_ms]}
    )

    assert frame.select(pw.classify(THRESHOLDS)).item() == expected


def test_sensitivity_counts_every_class_per_threshold_set():
    frame = pl.DataFrame(
        {
            "r2_measured": [0.9, 0.9, 0.2, 0.5],
            "r2_era5": [0.6, 0.2, 0.6, 0.55],
            "wind_sd_ms": [2.0] * 4,
        }
    )
    loose = pw.Thresholds(0.6, 0.4, 0.1, 0.1)

    out = pw.sensitivity(frame, [THRESHOLDS, loose])

    assert out.height == 2
    assert out.row(0, named=True)[pw.FAULTY] == 2
    # With a 0.1 margin, 0.55 vs 0.5 is no longer a fault.
    assert out.row(1, named=True)[pw.FAULTY] == 1
    assert out.row(1, named=True)[pw.UNEXPLAINED] == 1


def _utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


def test_impact_hours_counts_estimates_and_zero_flips():
    # Two plants in node N; plant F is the faulty one. Hour A (ends 12:00) is
    # limited with a training value; hour B (ends 13:00) has zero output and no
    # limit, with F reading 10 m/s and the other plant 1 m/s.
    times = [_utc(2022, 1, 1, 11, 30), _utc(2022, 1, 1, 12), _utc(2022, 1, 1, 12, 30),
             _utc(2022, 1, 1, 13)]  # fmt: skip
    plants = pl.DataFrame(
        {
            pw.PLANT: ["F"] * 4,
            pw.NODE: ["N"] * 4,
            pw.TIME: times,
            "flag_ok": [True] * 4,
            "wind_sum_ms": [10.0] * 4,
            "wind_readings": [1] * 4,
        },
        schema_overrides={pw.TIME: UTC_US, "wind_readings": pl.UInt32},
    )
    node_halfhours = pl.DataFrame(
        {
            pw.NODE: ["N"] * 4,
            pw.TIME: times,
            "limited": [True, False, False, False],
            "wind_sum_ms": [11.0] * 4,
            "wind_readings": [2] * 4,
        },
        schema_overrides={pw.TIME: UTC_US, "wind_readings": pl.UInt32},
    )
    node_hours = pl.DataFrame(
        {
            pw.NODE: ["N", "N"],
            pw.TIME: [_utc(2022, 1, 1, 12), _utc(2022, 1, 1, 13)],
            "row_present": [True, True],
            "generation_mw": [30.0, 0.0],
            "curtailment_known": [True, True],
            "limited_halfhours": [1, 0],
            "limit_mw": [20.0, None],
            "wind_ms": [5.5, 5.5],
            "train_generation_mw": [40.0, 0.0],
            "zero_without_cause": [False, True],
        },
        schema_overrides={pw.TIME: UTC_US, "limited_halfhours": pl.UInt8},
    )

    out = pw.impact_hours(plants, node_halfhours, node_hours, CONFIG.cut_in_ms).sort(
        pw.TIME
    )

    assert out["estimate_depends"].to_list() == [True, False]
    assert out["zero_hour"].to_list() == [False, True]
    assert out["zero_before"].to_list() == [False, True]
    assert out["zero_reconstructed"].to_list() == [False, True]
    # Without F's 10 m/s the node reads 1 m/s: a calm, so the zero is explained.
    assert out["zero_after"].to_list() == [False, False]


def test_impact_hours_without_any_other_reading_leaves_no_wind():
    t = [_utc(2022, 1, 1, 11, 30), _utc(2022, 1, 1, 12)]
    plants = pl.DataFrame(
        {
            pw.PLANT: ["F", "F"],
            pw.NODE: ["F", "F"],
            pw.TIME: t,
            "flag_ok": [True, True],
            "wind_sum_ms": [0.0, 0.0],
            "wind_readings": [1, 1],
        },
        schema_overrides={pw.TIME: UTC_US, "wind_readings": pl.UInt32},
    )
    node_halfhours = plants.select(
        pw.NODE, pw.TIME, pl.lit(False).alias("limited"), "wind_sum_ms", "wind_readings"
    )
    node_hours = pl.DataFrame(
        {
            pw.NODE: ["F"],
            pw.TIME: [_utc(2022, 1, 1, 12)],
            "row_present": [True],
            "generation_mw": [0.0],
            "curtailment_known": [True],
            "limited_halfhours": [0],
            "limit_mw": [None],
            "wind_ms": [0.0],
            "train_generation_mw": [0.0],
            "zero_without_cause": [False],
        },
        schema_overrides={
            pw.TIME: UTC_US,
            "limited_halfhours": pl.UInt8,
            "limit_mw": pl.Float64,
        },
    )

    out = pw.impact_hours(plants, node_halfhours, node_hours, CONFIG.cut_in_ms)

    # A dead sensor reading 0 makes the zero look calm; removed, nothing explains it.
    assert out.row(0, named=True)["zero_before"] is False
    assert out.row(0, named=True)["zero_after"] is True


def test_plant_halfhours_sum_valid_readings_and_label_the_hour():
    t0 = datetime(2022, 1, 1, 10, 0)
    rows = [
        ("P1", "CJU_A", t0, 8.0, 0, 10.0, 0),
        ("P1", "CJU_A", t0 + timedelta(minutes=30), 9.0, 1, 10.0, 0),
    ]

    out = pw.plant_halfhours(_detail(rows), CONFIG).collect().sort(pw.TIME)

    assert out["flag_ok"].to_list() == [True, False]
    assert out["wind_readings"].to_list() == [1, 0]
    assert out["hour"].to_list() == [_utc(2022, 1, 1, 14)] * 2
    assert out[pw.MONTH].to_list() == [date(2022, 1, 1)] * 2


def test_binned_r2_is_null_for_stuck_output():
    wind = np.linspace(0, 15, 500)
    pairs = _pairs(wind, wind, np.full(500, 27.591))

    fit = pw.binned_r2(pw.bin_sums(pairs), pw.PLANT_KEYS).row(0, named=True)

    assert fit["r2_measured"] is None
    assert fit["r2_era5"] is None


def test_unfiltered_silver_is_built_apart_from_the_pipeline(tmp_path, monkeypatch):
    paths = DataPaths(tmp_path / "data")
    paths.bronze.mkdir(parents=True)
    built = []
    monkeypatch.setattr(
        pw, "build_all", lambda _, to, config, names: built.append((to, config, names))
    )

    unfiltered = pw.build_unfiltered_silver(paths, tmp_path / "unfiltered")
    pw.build_unfiltered_silver(paths, tmp_path / "unfiltered")  # second run reuses

    to, config, names = built[0]
    assert to == unfiltered and unfiltered.silver != paths.silver
    assert unfiltered.bronze.resolve() == paths.bronze.resolve()
    assert config.faulty_wind_spans == ()
    assert names == pw.UNFILTERED_TABLES


@pytest.mark.parametrize("spans", [[], [["P1", "2022-01-01", "2022-01-01"]]])
def test_impact_needs_silver_with_the_faulty_wind_still_in(tmp_path, spans):
    paths = DataPaths(tmp_path)
    table = paths.silver / "ons_node_halfhour"
    table.mkdir(parents=True)
    meta = {"config": {"faulty_wind_spans": spans}}
    (table / META_FILENAME).write_text(json.dumps(meta))

    if spans:
        with pytest.raises(ValueError, match="faulty_wind_spans"):
            pw.require_unfiltered_wind(paths)
        with pytest.raises(ValueError, match="faulty_wind_spans"):
            pw.train_target_totals(paths, datetime(2024, 11, 1))
    else:
        pw.require_unfiltered_wind(paths)
