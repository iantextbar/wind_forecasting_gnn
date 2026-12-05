from datetime import date, datetime, time, timedelta

import polars as pl

from scripts.eda.time_conventions import (
    ReferenceEvent,
    candidate_labels,
    days_with_irregular_hours,
    first_drop,
    floor_to_step,
    interval_offsets,
    local_day_lengths,
    system_total,
)

HALF_HOUR = timedelta(minutes=30)
HOUR = timedelta(hours=1)
EVENT = ReferenceEvent(
    name="test event",
    brasilia_time=datetime(2023, 8, 15, 8, 31),
    utc_offset=timedelta(hours=-3),
    source="synthetic",
)


def test_floor_to_step_aligns_to_midnight():
    assert floor_to_step(datetime(2023, 8, 15, 8, 31), HALF_HOUR) == datetime(
        2023, 8, 15, 8, 30
    )
    assert floor_to_step(datetime(2023, 8, 15, 8, 31), HOUR) == datetime(2023, 8, 15, 8)


def test_event_utc_time_undoes_the_offset():
    assert EVENT.utc_time == datetime(2023, 8, 15, 11, 31)


def test_candidate_labels_cover_both_clocks_and_both_label_conventions():
    labels = candidate_labels(EVENT, HALF_HOUR)
    by_convention = {
        (row["clock"], row["label"]): row["first_affected"]
        for row in labels.iter_rows(named=True)
    }

    assert by_convention == {
        ("Brasília", "interval start"): datetime(2023, 8, 15, 8, 30),
        ("Brasília", "interval end"): datetime(2023, 8, 15, 9, 0),
        ("UTC", "interval start"): datetime(2023, 8, 15, 11, 30),
        ("UTC", "interval end"): datetime(2023, 8, 15, 12, 0),
    }


def test_system_total_sums_across_rows_and_counts_them():
    lf = pl.LazyFrame(
        {
            "t": [datetime(2023, 1, 1, h) for h in (0, 0, 1, 2)],
            "v": [1.0, 2.0, 5.0, 7.0],
        }
    )

    totals = system_total(
        lf, "t", "v", datetime(2023, 1, 1, 0), datetime(2023, 1, 1, 1)
    ).collect()

    assert totals["total"].to_list() == [3.0, 5.0]
    assert totals["rows"].to_list() == [2, 1]


def test_first_drop_finds_a_partial_fall_but_ignores_normal_variation():
    # The first affected hour falls ~40% (half of it is pre-event); later hours
    # fall further but relative to an already-low level.
    totals = pl.DataFrame(
        {
            "t": [datetime(2023, 1, 1, h) for h in range(5)],
            "total": [100.0, 98.0, 60.0, 20.0, 19.0],
        }
    )

    assert first_drop(totals, "t") == datetime(2023, 1, 1, 2)


def test_first_drop_returns_none_without_a_fall():
    totals = pl.DataFrame(
        {"t": [datetime(2023, 1, 1, h) for h in range(3)], "total": [1.0, 0.9, 1.1]}
    )

    assert first_drop(totals, "t") is None


def test_days_with_irregular_hours_flags_a_skipped_hour():
    skipped = [datetime(2017, 10, 15, h) for h in range(1, 24)]
    full = [datetime(2017, 10, 16, h) for h in range(24)]
    lf = pl.LazyFrame({"t": skipped + full})

    irregular = days_with_irregular_hours(lf, "t").collect()

    assert irregular["date"].to_list() == [date(2017, 10, 15)]
    assert irregular["hours"].to_list() == [23]


def test_local_day_lengths_find_brazilian_daylight_saving_transitions():
    # 2017-10-15: clocks jumped from 00:00 to 01:00. 2018-02-17: clocks went back
    # at midnight, so 23:00 on the 17th happened twice.
    lengths = local_day_lengths(date(2017, 10, 1), date(2018, 2, 28))

    assert dict(zip(lengths["date"], lengths["hours"], strict=True)) == {
        date(2017, 10, 15): 23,
        date(2018, 2, 17): 25,
    }


def test_local_day_lengths_find_nothing_after_daylight_saving_ended():
    assert local_day_lengths(date(2021, 1, 1), date(2021, 12, 31)).is_empty()


def test_interval_offsets_measure_minutes_from_the_label():
    lf = pl.LazyFrame(
        {
            "label": [datetime(2021, 10, 1, 7, 30)],
            "start": [time(7, 39)],
            "end": [time(7, 59)],
        }
    )

    offsets = interval_offsets(lf, "label", "start", "end").collect()

    assert offsets["start_offset_min"].to_list() == [9]
    assert offsets["end_offset_min"].to_list() == [29]
