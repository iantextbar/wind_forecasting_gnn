"""INMET weather stations next to the wind-farm nodes: distance and time alignment.

Station observations are labelled in UTC (``data`` + ``hora_utc``); ONS values in
Brasília time at the start of their interval (D-030). Comparing the two wind series
at a range of lags shows where INMET's hourly value sits in time, and checks the
ONS clock in every year the plant detail covers.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import timedelta

import polars as pl

EARTH_RADIUS_KM = 6371.0088  # mean Earth radius (IUGG)
ONS_TIME_ZONE = "America/Sao_Paulo"  # D-030


def haversine_km(lat1: pl.Expr, lon1: pl.Expr, lat2: pl.Expr, lon2: pl.Expr) -> pl.Expr:
    """Great-circle distance in km between points given in decimal degrees."""
    phi1, phi2 = lat1.radians(), lat2.radians()
    dphi = (lat2 - lat1).radians()
    dlmb = (lon2 - lon1).radians()
    a = (dphi / 2).sin() ** 2 + phi1.cos() * phi2.cos() * (dlmb / 2).sin() ** 2

    return 2 * EARTH_RADIUS_KM * a.sqrt().arcsin()


def latest_positions(stations: pl.DataFrame) -> pl.DataFrame:
    """One row per station: its position in its latest yearly file.

    Station lines change between years (coordinates, altitude); the latest is the
    one in force during the study period. Columns: ``codigo_wmo``, ``latitude``,
    ``longitude``, ``altitude``, ``first_year``, ``last_year``.
    """
    return (
        stations.sort("codigo_wmo", "periodo_inicio")
        .group_by("codigo_wmo", maintain_order=True)
        .agg(
            pl.col("latitude", "longitude", "altitude").last(),
            pl.col("periodo_inicio").min().dt.year().alias("first_year"),
            pl.col("periodo_inicio").max().dt.year().alias("last_year"),
        )
    )


def pair_distances(
    nodes: pl.DataFrame, stations: pl.DataFrame, node: str, station: str
) -> pl.DataFrame:
    """Distance in km of every (node, station) pair, sorted by node then distance.

    Both frames have ``latitude`` and ``longitude`` (decimal degrees).
    """
    left = nodes.select(
        node, pl.col("latitude").alias("lat_n"), pl.col("longitude").alias("lon_n")
    )
    right = stations.select(
        station, pl.col("latitude").alias("lat_s"), pl.col("longitude").alias("lon_s")
    )

    return (
        left.join(right, how="cross")
        .with_columns(
            haversine_km(
                pl.col("lat_n"), pl.col("lon_n"), pl.col("lat_s"), pl.col("lon_s")
            ).alias("distance_km")
        )
        .select(node, station, "distance_km")
        .sort(node, "distance_km")
    )


def inmet_instant() -> pl.Expr:
    """INMET observation time as a naive UTC datetime (``data`` + ``hora_utc``)."""
    return pl.col("data").dt.combine(pl.col("hora_utc"))


def ons_to_utc(col: str) -> pl.Expr:
    """ONS naive Brasília legal time to naive UTC (D-030)."""
    return (
        pl.col(col)
        .dt.replace_time_zone(ONS_TIME_ZONE)
        .dt.convert_time_zone("UTC")
        .dt.replace_time_zone(None)
    )


def without_daily_cycle(value: str, group: str, time: str) -> pl.Expr:
    """``value`` minus its mean for the same group, calendar month and hour of day.

    Wind in northeast Brazil has a strong daily cycle; correlating raw series mixes
    that shared cycle with the weather-driven variations the lag test needs.
    """
    keys = [pl.col(group), pl.col(time).dt.month(), pl.col(time).dt.hour()]
    return pl.col(value) - pl.col(value).mean().over(keys)


def lag_correlation(
    frame: pl.DataFrame,
    group: str,
    time: str,
    x: str,
    y: str,
    lags: Iterable[int],
    step: timedelta,
) -> pl.DataFrame:
    """Pearson correlation of ``x(t)`` with ``y(t + lag·step)``, pooled over groups.

    ``frame`` holds one row per (group, time) with ``x`` and ``y`` (nulls allowed).
    A positive lag pairs ``x`` with a *later* ``y``.

    Returns columns ``lag`` (steps), ``offset_min`` (lag in minutes), ``pairs``
    (non-null pairs used) and ``corr``.
    """
    xs = frame.select(group, time, x)
    rows = []
    for lag in lags:
        # Subtracting a Python timedelta changes the time unit to µs; cast back so
        # the join keys match frames stored in ns (as ONS timestamps are).
        shifted_time = (pl.col(time) - lag * step).cast(frame.schema[time])
        shifted = frame.select(group, shifted_time.alias(time), y)
        joined = xs.join(shifted, on=[group, time]).drop_nulls([x, y])
        rows.append(
            {
                "lag": lag,
                "offset_min": int(lag * step / timedelta(minutes=1)),
                "pairs": joined.height,
                "corr": joined.select(pl.corr(x, y)).item()
                if joined.height > 1
                else None,
            }
        )

    return pl.DataFrame(rows)


def wind_components(speed: str, direction: str) -> list[pl.Expr]:
    """Eastward ``u`` and northward ``v`` wind (m/s) from speed and direction.

    Direction is meteorological: where the wind blows *from*, degrees clockwise from
    north. A north wind (0°) blows southward, so ``v`` is negative. Averages and
    interpolations use these components, never angles (CLAUDE.md).
    """
    theta = pl.col(direction).radians()
    return [
        (-pl.col(speed) * theta.sin()).alias("u"),
        (-pl.col(speed) * theta.cos()).alias("v"),
    ]
