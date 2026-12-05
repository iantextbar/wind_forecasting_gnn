import math
from datetime import date, datetime, time, timedelta

import polars as pl
import pytest

from scripts.eda.stations import (
    haversine_km,
    inmet_instant,
    lag_correlation,
    latest_positions,
    ons_to_utc,
    pair_distances,
    wind_components,
    without_daily_cycle,
)

HOUR = timedelta(hours=1)


def test_one_degree_of_latitude_is_about_111_km():
    km = pl.select(
        haversine_km(pl.lit(0.0), pl.lit(-40.0), pl.lit(1.0), pl.lit(-40.0))
    ).item()

    assert km == pytest.approx(111.2, abs=0.1)


def test_latest_positions_take_the_last_yearly_file():
    stations = pl.DataFrame(
        {
            "codigo_wmo": ["A1", "A1"],
            "periodo_inicio": [date(2019, 1, 1), date(2024, 1, 1)],
            "latitude": [-5.0, -5.1],
            "longitude": [-36.0, -36.1],
            "altitude": [10.0, 12.0],
        }
    )

    latest = latest_positions(stations)

    assert latest.row(0, named=True) == {
        "codigo_wmo": "A1",
        "latitude": -5.1,
        "longitude": -36.1,
        "altitude": 12.0,
        "first_year": 2019,
        "last_year": 2024,
    }


def test_pair_distances_sort_each_node_by_distance():
    nodes = pl.DataFrame({"node": ["n"], "latitude": [0.0], "longitude": [0.0]})
    stations = pl.DataFrame(
        {"st": ["far", "near"], "latitude": [1.0, 0.1], "longitude": [0.0, 0.0]}
    )

    pairs = pair_distances(nodes, stations, "node", "st")

    assert pairs["st"].to_list() == ["near", "far"]


def test_inmet_instant_combines_date_and_utc_hour():
    frame = pl.DataFrame({"data": [date(2023, 8, 15)], "hora_utc": [time(11, 0)]})

    assert frame.select(inmet_instant()).item() == datetime(2023, 8, 15, 11)


def test_ons_to_utc_adds_three_hours_after_daylight_saving_ended():
    frame = pl.DataFrame({"t": [datetime(2023, 8, 15, 8, 30)]})

    assert frame.select(ons_to_utc("t")).item() == datetime(2023, 8, 15, 11, 30)


def test_without_daily_cycle_removes_the_mean_of_each_hour():
    frame = pl.DataFrame(
        {
            "g": ["a"] * 4,
            "t": [datetime(2023, 1, d, 12) for d in (1, 2)]
            + [datetime(2023, 1, d, 13) for d in (1, 2)],
            "v": [1.0, 3.0, 10.0, 20.0],
        }
    )

    anomalies = frame.select(without_daily_cycle("v", "g", "t")).to_series().to_list()

    assert anomalies == [-1.0, 1.0, -5.0, 5.0]


def test_lag_correlation_peaks_where_y_follows_x():
    n = 200
    signal = [math.sin(i / 3) + 0.3 * math.cos(i / 1.7) for i in range(n)]
    t0 = datetime(2023, 1, 1)
    # y repeats x two steps later.
    frame = pl.DataFrame(
        {
            "g": ["a"] * n,
            "t": [t0 + i * HOUR for i in range(n)],
            "x": signal,
            "y": [None, None] + signal[:-2],
        }
    )

    result = lag_correlation(frame, "g", "t", "x", "y", range(-3, 4), HOUR)

    best = result.sort("corr", descending=True).row(0, named=True)
    assert best["lag"] == 2
    assert best["corr"] == pytest.approx(1.0)
    assert best["offset_min"] == 120


def test_wind_components_follow_the_meteorological_convention():
    frame = pl.DataFrame({"s": [10.0, 10.0], "d": [0.0, 90.0]})

    uv = frame.select(wind_components("s", "d"))

    # From the north: blows south (v < 0). From the east: blows west (u < 0).
    assert uv["u"][0] == pytest.approx(0.0, abs=1e-9)
    assert uv["v"][0] == pytest.approx(-10.0)
    assert uv["u"][1] == pytest.approx(-10.0)
    assert uv["v"][1] == pytest.approx(0.0, abs=1e-9)


def test_lag_correlation_keeps_nanosecond_timestamps_joinable():
    t0 = datetime(2023, 1, 1)
    frame = pl.DataFrame(
        {
            "g": ["a"] * 4,
            "t": [t0 + i * HOUR for i in range(4)],
            "x": [1.0, 2.0, 3.0, 5.0],
            "y": [1.0, 2.0, 3.0, 5.0],
        }
    ).with_columns(pl.col("t").cast(pl.Datetime("ns")))

    result = lag_correlation(frame, "g", "t", "x", "y", [0, 1], HOUR)

    assert result["pairs"].to_list() == [4, 3]
