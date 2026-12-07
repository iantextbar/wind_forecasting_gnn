"""Distances, bearings and mean directions on the sphere, as Polars expressions.

Positions are decimal degrees (WGS84); directions are degrees clockwise from north.
"""

from __future__ import annotations

import polars as pl

EARTH_RADIUS_KM = 6371.0088  # mean Earth radius (IUGG)


def haversine_km(lat1: pl.Expr, lon1: pl.Expr, lat2: pl.Expr, lon2: pl.Expr) -> pl.Expr:
    """Great-circle distance in km between points given in decimal degrees."""
    phi1, phi2 = lat1.radians(), lat2.radians()
    dphi = (lat2 - lat1).radians()
    dlmb = (lon2 - lon1).radians()
    a = (dphi / 2).sin() ** 2 + phi1.cos() * phi2.cos() * (dlmb / 2).sin() ** 2

    return 2 * EARTH_RADIUS_KM * a.sqrt().arcsin()


def bearing_deg(lat1: pl.Expr, lon1: pl.Expr, lat2: pl.Expr, lon2: pl.Expr) -> pl.Expr:
    """Initial great-circle bearing from point 1 to 2, degrees clockwise from north."""
    phi1, phi2 = lat1.radians(), lat2.radians()
    dlmb = (lon2 - lon1).radians()
    y = dlmb.sin() * phi2.cos()
    x = phi1.cos() * phi2.sin() - phi1.sin() * phi2.cos() * dlmb.cos()

    return (pl.arctan2(y, x).degrees() + 360) % 360


def circular_mean_deg(degrees: pl.Expr) -> pl.Expr:
    """Mean direction of angles in degrees (averaging unit vectors, not numbers).

    An aggregation: use it inside ``group_by(...).agg`` or ``select``.
    """
    rad = degrees.radians()
    return (pl.arctan2(rad.sin().mean(), rad.cos().mean()).degrees() + 360) % 360


def angle_difference_deg(a: pl.Expr, b: pl.Expr) -> pl.Expr:
    """Smallest absolute difference between two directions, in [0, 180] degrees."""
    d = (a - b).abs() % 360
    return pl.when(d > 180).then(360 - d).otherwise(d)


def weighted_centre(
    frame: pl.DataFrame, by: str | list[str], weight: str, lat: str, lon: str
) -> pl.DataFrame:
    """Weight-averaged position per group (decimal degrees: ``latitude``,
    ``longitude``).

    Averaging degrees is accurate over the tens of km a node spans; it would not be
    across the antimeridian, which Brazil does not reach.
    """
    w = pl.col(weight)

    return frame.group_by(by).agg(
        ((pl.col(lat) * w).sum() / w.sum()).alias("latitude"),
        ((pl.col(lon) * w).sum() / w.sum()).alias("longitude"),
    )
