"""Direction geometry of wind-driven edges: the one definition of "upwind".

An edge from source i to destination j follows the wind **at its source**: it is on
when the air leaving i heads for j (D-004, D-035). The destination's wind plays no
part. Arrays are ``[dst, src]``, like gold's ``static/bearing_deg`` (D-040).
"""

from __future__ import annotations

import numpy as np


def alignment(u, v, sin_bearing, cos_bearing):
    """cos θ between each source's wind and the line from it to each destination.

    +1: the wind blows from the source straight at the destination; −1: straight
    away from it; 0: across. NaN where the source is calm or has no wind, and where
    the bearing is NaN (the diagonal).

    Only operators and indexing are used, so it takes any array type that has
    them: numpy, or the tensors of an edge builder.

    Args:
        u, v: ``[..., N_src]`` eastward and northward wind (any unit).
        sin_bearing, cos_bearing: ``[N_dst, N_src]``, of the bearing from source to
            destination, clockwise from north (``static/bearing_deg``). Fixed
            geometry, so a caller computes them once.

    Returns:
        ``[..., N_dst, N_src]``.
    """
    u, v = u[..., None, :], v[..., None, :]
    speed = (u * u + v * v) ** 0.5

    return (u * sin_bearing + v * cos_bearing) / speed


def wind_from_direction(from_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit wind ``(u, v)`` blowing **from** ``from_deg`` (meteorological, degrees
    clockwise from north), so a fixed prevailing direction goes through
    :func:`alignment` like an hourly wind.
    """
    radians = np.radians(from_deg)

    return -np.sin(radians), -np.cos(radians)
