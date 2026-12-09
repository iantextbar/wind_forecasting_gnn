"""Silver's time convention: UTC labels at the end of each interval (D-030, D-038)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import polars as pl
import pytest
from polars.exceptions import ComputeError

from scripts.silver.config import SilverConfig
from scripts.silver.time import (
    HALF_HOUR,
    HOUR,
    hour_grid,
    month_windows,
    ons_bounds,
    ons_interval_end,
    study_window,
)


def labels(local: list[datetime], step: timedelta) -> list[datetime]:
    frame = pl.DataFrame({"din_instante": local}).cast(
        {"din_instante": pl.Datetime("ns")}
    )
    return frame.select(ons_interval_end("din_instante", step))[
        "din_instante"
    ].to_list()


def test_blackout_half_hour_is_labelled_at_its_utc_end():
    # 2023-08-15 blackout at 08:30 Brasília (UTC−3): the half-hour starting then
    # (D-030 evidence) ends at 12:00 UTC.
    assert labels([datetime(2023, 8, 15, 8, 30)], HALF_HOUR) == [
        datetime(2023, 8, 15, 12, 0, tzinfo=UTC)
    ]
    assert labels([datetime(2023, 8, 15, 8, 0)], HOUR) == [
        datetime(2023, 8, 15, 12, 0, tzinfo=UTC)
    ]


def test_daylight_saving_times_raise():
    # Clocks jumped from 00:00 to 01:00 on 2018-11-04: 00:30 never existed there.
    with pytest.raises(ComputeError):
        labels([datetime(2018, 11, 4, 0, 30)], HOUR)


def test_study_window_holds_whole_intervals_only():
    window = study_window(SilverConfig())

    assert window.start == datetime(2021, 10, 1, 4, tzinfo=UTC)  # 00–01 local
    assert window.end - HOUR == datetime(2026, 11, 1, 3, tzinfo=UTC)  # 23–00 local
    assert study_window(SilverConfig(), HALF_HOUR).start == datetime(
        2021, 10, 1, 3, 30, tzinfo=UTC
    )


@pytest.mark.parametrize("step", [HOUR, HALF_HOUR])
def test_month_windows_tile_the_study_window(step):
    windows = month_windows(SilverConfig(), step)
    study = study_window(SilverConfig(), step)

    assert windows[0].start == study.start
    assert windows[-1].end == study.end
    assert all(a.end == b.start for a, b in zip(windows, windows[1:], strict=False))
    assert all(w.start.day == 1 and w.start.hour == 0 for w in windows[1:])


def test_hour_grid_counts_every_hour():
    window = study_window(SilverConfig())
    grid = hour_grid(window)

    assert grid.len() == (window.end - window.start) // HOUR
    assert grid.dtype == pl.Datetime("us", "UTC")


@pytest.mark.parametrize("step", [HOUR, HALF_HOUR])
def test_ons_bounds_select_exactly_the_window(step):
    window = month_windows(SilverConfig(), step)[3]
    start, end = ons_bounds(window, step)
    local = pl.datetime_range(
        start - 2 * step, end + 2 * step, step, eager=True, time_unit="ns"
    ).to_list()

    inside = [
        t
        for t, label in zip(local, labels(local, step), strict=True)
        if window.start <= label < window.end
    ]
    assert inside[0] == start
    assert inside[-1] == end - step
