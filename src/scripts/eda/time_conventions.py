"""Checks of the clock and interval-label convention behind ONS's naive timestamps.

ONS stores ``din_instante`` without a time zone, and its data dictionaries do not
state the clock. Weather data (ERA5, INMET) is in UTC, so a wrong assumption shifts
weather against generation by 3 h: in one direction it only weakens the signal, in
the other it feeds the model weather from after the forecast origin (leakage).

Two independent checks, both using generation only:

- **A reference event:** a grid event whose wall-clock time is known from ONS's own
  reports. The interval in which total wind output first falls identifies both the
  clock (Brasília time or UTC) and whether a timestamp labels the start or the end
  of the interval it averages.
- **Daylight saving:** a clock that follows Brazilian daylight saving (until 2019)
  skips one hour on the day it starts. UTC and fixed offsets never do.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta

import polars as pl

# Brasília legal time, daylight saving included (in force until February 2019).
BRASILIA_TZ = "America/Sao_Paulo"
HOURS_PER_DAY = 24

# The first affected interval only partly follows the event: an hourly mean that
# includes a trip at hh:30 keeps half its pre-trip level, so it falls ~40-50%.
# Normal step-to-step changes of national wind output are a few percent (≤ 3% on
# the morning of the 2023-08-15 event), so a 20% fall separates the two cleanly.
MIN_FALL_FRACTION = 0.2


@dataclass(frozen=True)
class ReferenceEvent:
    """A grid event whose wall-clock time is known independently of the data.

    ``brasilia_time`` is naive, in Brasília legal time; ``utc_offset`` is Brasília's
    offset from UTC on that date.
    """

    name: str
    brasilia_time: datetime
    utc_offset: timedelta
    source: str

    @property
    def utc_time(self) -> datetime:
        return self.brasilia_time - self.utc_offset


BLACKOUT_2023_08_15 = ReferenceEvent(
    name="2023-08-15 blackout",
    brasilia_time=datetime(2023, 8, 15, 8, 30),
    # No daylight saving after 2019: Brasília time is UTC-3 all year.
    utc_offset=timedelta(hours=-3),
    source=(
        "ONS, Relatório de Análise de Perturbação 'RAP 2023.08.15 08h30min': "
        "opening of the 500 kV Quixadá-Fortaleza II line (Ceará), after which "
        "northeast wind generation fell sharply. Press reports give 08:30-08:31; "
        "either minute falls in the same half-hour."
    ),
)


def floor_to_step(instant: datetime, step: timedelta) -> datetime:
    """Start of the ``step``-long interval containing ``instant``.

    ``step`` must divide a day (30 min, 1 h), so intervals align with midnight.
    """
    midnight = instant.replace(hour=0, minute=0, second=0, microsecond=0)
    return instant - (instant - midnight) % step


def candidate_labels(event: ReferenceEvent, step: timedelta) -> pl.DataFrame:
    """The timestamp of the first affected interval under each convention.

    Columns: ``clock`` (``Brasília`` or ``UTC``), ``label`` (``interval start`` or
    ``interval end``), ``first_affected`` (naive datetime as it would be stored).
    """
    rows = []
    for clock, instant in (("Brasília", event.brasilia_time), ("UTC", event.utc_time)):
        start = floor_to_step(instant, step)
        rows.append(
            {"clock": clock, "label": "interval start", "first_affected": start}
        )
        rows.append(
            {"clock": clock, "label": "interval end", "first_affected": start + step}
        )

    return pl.DataFrame(rows)


def system_total(
    lf: pl.LazyFrame,
    time_col: str,
    value_col: str,
    start: datetime,
    end: datetime,
) -> pl.LazyFrame:
    """Sum of ``value_col`` over all rows at each timestamp in ``[start, end]``.

    Also counts the rows behind each sum: a drop caused by missing rows would
    otherwise look like a drop in output.
    """
    return (
        lf.filter(pl.col(time_col).is_between(start, end))
        .group_by(time_col)
        .agg(pl.col(value_col).sum().alias("total"), pl.len().alias("rows"))
        .sort(time_col)
    )


def first_drop(
    totals: pl.DataFrame,
    time_col: str,
    value_col: str = "total",
    min_fall: float = MIN_FALL_FRACTION,
) -> datetime | None:
    """First timestamp whose value is below ``(1 - min_fall)`` × the previous one.

    ``totals`` must be on a regular grid (consecutive rows one step apart).
    """
    ordered = totals.sort(time_col)
    hits = ordered.filter(
        pl.col(value_col) < (1 - min_fall) * pl.col(value_col).shift(1)
    )

    return hits[time_col][0] if hits.height else None


def days_with_irregular_hours(
    lf: pl.LazyFrame, time_col: str, expected_hours: int = HOURS_PER_DAY
) -> pl.LazyFrame:
    """Days on which the data has a number of distinct clock hours ≠ ``expected``.

    Columns: ``date``, ``hours`` (distinct hours seen), ``rows``. A missing hour can
    also come from an outage of the whole dataset, so match the result against
    :func:`local_day_lengths` before reading it as daylight saving.
    """
    return (
        lf.group_by(pl.col(time_col).dt.date().alias("date"))
        .agg(
            pl.col(time_col).dt.hour().n_unique().alias("hours"),
            pl.len().alias("rows"),
        )
        .filter(pl.col("hours") != expected_hours)
        .sort("date")
    )


def local_day_lengths(start: date, end: date, tz: str = BRASILIA_TZ) -> pl.DataFrame:
    """Local days in ``[start, end]`` whose length in ``tz`` is not 24 hours.

    Columns: ``date`` (local), ``hours`` (23 when daylight saving starts, 25 when it
    ends). Built by counting UTC hours per local date, so no ambiguous or skipped
    local time has to be resolved.
    """
    utc_hours = pl.datetime_range(
        datetime(start.year, start.month, start.day),
        datetime(end.year, end.month, end.day) + timedelta(days=2),
        interval="1h",
        time_zone="UTC",
        eager=True,
    )
    local_dates = utc_hours.dt.convert_time_zone(tz).dt.date()

    return (
        pl.DataFrame({"date": local_dates})
        .filter(pl.col("date").is_between(start, end))
        .group_by("date")
        .agg(pl.len().alias("hours"))
        .filter(pl.col("hours") != HOURS_PER_DAY)
        .sort("date")
    )


def interval_offsets(
    lf: pl.LazyFrame, label_col: str, start_col: str, end_col: str
) -> pl.LazyFrame:
    """Minutes from each row's label to the start and end times it reports.

    For data whose labels mark the interval start, a half-hourly row's events lie
    in ``[0, 30)`` minutes after its label. ``start_col`` and ``end_col`` are times
    of day (``pl.Time``) in the same clock as ``label_col``.
    Columns added: ``start_offset_min``, ``end_offset_min``.
    """
    label_tod = pl.col(label_col) - pl.col(label_col).dt.truncate("1d")

    def offset(col: str) -> pl.Expr:
        return (pl.col(col).cast(pl.Duration("ns")) - label_tod).dt.total_minutes()

    return lf.with_columns(
        offset(start_col).alias("start_offset_min"),
        offset(end_col).alias("end_offset_min"),
    )
