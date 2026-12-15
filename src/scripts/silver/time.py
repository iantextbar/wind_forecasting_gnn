"""Silver's single time convention: UTC, labelled at the end of each interval.

Every silver time column (``time``) is the UTC instant at which a value becomes
complete, i.e. available (D-038, convention B):
- ONS ``din_instante`` is Brasília legal time labelling the **start** of an hourly or
  half-hourly mean (D-030); silver converts it to UTC and adds the step.
- ERA5 ``valid_time`` is already UTC; instantaneous values describe that instant,
  accumulations the hour ending at it (D-034), so it is kept as is.

Then one rule holds for every source: at a forecast origin T, a value is an input iff
``time <= T``, and the target for horizon h is the value labelled ``T + h``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import polars as pl

from scripts.silver.config import SilverConfig

ONS_TIME_ZONE = "America/Sao_Paulo"  # D-030
TIME = "time"
TIME_DTYPE = pl.Datetime("us", "UTC")
HOUR = timedelta(hours=1)
HALF_HOUR = timedelta(minutes=30)


@dataclass(frozen=True)
class Window:
    """Half-open range ``[start, end)`` of silver time labels (UTC, aware)."""

    start: datetime
    end: datetime

    def contains(self, col: str = TIME) -> pl.Expr:
        return pl.col(col).is_between(self.start, self.end, closed="left")


def ons_interval_end(col: str, step: timedelta) -> pl.Expr:
    """ONS start-labelled local time → UTC end of its interval (``TIME_DTYPE``).

    Ambiguous or non-existent local times raise: the study period has no daylight
    saving (it ended in 2019), so either would mean the convention changed.
    """
    utc = (
        pl.col(col)
        .cast(pl.Datetime("us"))
        .dt.replace_time_zone(ONS_TIME_ZONE, ambiguous="raise", non_existent="raise")
        .dt.convert_time_zone("UTC")
    )
    return utc + step


def local_start[T: (pl.Expr, pl.Series)](time: T, step: timedelta = HOUR) -> T:
    """Brasília time at the **start** of the interval each silver label closes.

    Calendar keys (hour of day, day, month, season) come from this, everywhere: an
    hour counts as the hour it begins in, so the label 04:00 UTC, which covers
    00:00–01:00 local, is hour 0.

    Args:
        time: end-labelled UTC times (``TIME_DTYPE``), a series or an expression.
        step: length of the interval.
    """
    return (time - step).dt.convert_time_zone(ONS_TIME_ZONE)


def local_to_utc(moment: datetime) -> datetime:
    """A naive ONS local time as an aware UTC datetime."""
    return moment.replace(tzinfo=ZoneInfo(ONS_TIME_ZONE)).astimezone(UTC)


def utc_to_local(moment: datetime) -> datetime:
    """An aware UTC datetime as naive ONS local time."""
    return moment.astimezone(ZoneInfo(ONS_TIME_ZONE)).replace(tzinfo=None)


def study_window(config: SilverConfig, step: timedelta = HOUR) -> Window:
    """Labels of the intervals of length ``step`` inside the study period.

    An interval belongs to it when its whole span does, so the first label is one
    step after the start and the last is the end itself; ``Window`` is half-open,
    hence the end shifted by one step.
    """
    start = local_to_utc(config.study_start_local) + step
    end = local_to_utc(config.study_end_local) + step
    return Window(start, end)


def hour_grid(window: Window) -> pl.Series:
    """Every hourly label in ``window``, as a ``TIME`` series."""
    return pl.datetime_range(
        window.start, window.end, HOUR, closed="left", eager=True, time_unit="us"
    ).alias(TIME)


def month_windows(config: SilverConfig, step: timedelta = HOUR) -> list[Window]:
    """The study window of ``step`` cut at UTC month boundaries, in time order.

    Large tables are built and stored one such window at a time (D-038).
    """
    study = study_window(config, step)
    bounds = pl.datetime_range(
        study.start.replace(day=1, hour=0, minute=0),
        study.end,
        "1mo",
        eager=True,
        time_zone="UTC",
    ).to_list()
    cuts = [study.start, *(b for b in bounds if study.start < b < study.end), study.end]

    return [Window(a, b) for a, b in zip(cuts, cuts[1:], strict=False)]


def ons_bounds(window: Window, step: timedelta) -> tuple[datetime, datetime]:
    """Naive local ``din_instante`` range ``[start, end)`` whose labels fall in
    ``window``.

    Filtering on the stored column, not on a converted one, lets Parquet skip the
    parts outside the window.
    """
    return utc_to_local(window.start - step), utc_to_local(window.end - step)
