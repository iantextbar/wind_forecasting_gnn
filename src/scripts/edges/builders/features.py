"""Edge features: computed per edge that is on, never per pair (MODEL_PLAN §A.2).

Every builder attaches its features through :func:`edge_features`, so an edge has
the same features whichever builder put it in the list. That is what lets any
decay combine with any builder: a decay on a sparse graph gives exactly the full
graph's weights restricted to the same edges.

The hourly wind features follow the source's wind, like the edge's direction
(``scripts.edges.geometry``, D-004, D-035).
"""

from __future__ import annotations

import torch
from einops import rearrange
from torch import Tensor

from scripts.edges.base import GEOMETRY_FEATURES, geometry_features
from scripts.edges.geometry import alignment
from scripts.loader.batch import Batch, StaticContext

WIND_FEATURES = ("alignment", "along_km", "cross_km", "speed_ms")
"""Hourly features, only with ``wind_features=true`` (D-035):

- ``alignment``: cos θ between the source's wind and the bearing source →
  destination; 0 on a self-loop and where the source is calm or has no wind.
- ``along_km``, ``cross_km``: distance along and across that wind (d·cos θ and
  d·|sin θ|). D-035 feeds these instead of a travel time d / (speed · cos θ),
  which blows up as cos θ → 0 and turns negative against the wind.
- ``speed_ms``: the source's wind speed (m/s); 0 where it has no wind.
"""

_DISTANCE, _SIN, _COS = (
    GEOMETRY_FEATURES.index(name)
    for name in ("distance_km", "sin_bearing", "cos_bearing")
)


def window_wind(batch: Batch, steps: int) -> Tensor:
    """``[B·T', N, 2]`` u, v (m/s) of each graph's hour, graph g = b·T' + t.

    T' = 1 reads only the origin's slice (the last input hour), so a graph built
    at the origin never sees the wind of the hours before it; T' = L reads every
    input hour, each graph its own.
    """
    return rearrange(batch.wind[:, -steps:], "b t n c -> (b t) n c")


def feature_names(wind_features: bool) -> tuple[str, ...]:
    """Column names of :func:`edge_features`'s output."""
    return GEOMETRY_FEATURES + (WIND_FEATURES if wind_features else ())


def edge_features(context: StaticContext, index: Tensor, wind: Tensor | None) -> Tensor:
    """``[E, F]`` float features of the edges ``index`` (``[2, E]``, flat).

    Args:
        context: the run's static geometry.
        index: flat node indices g·N + n; row 0 source, row 1 destination.
        wind: ``[B·T', N, 2]`` from :func:`window_wind` to attach the hourly
            :data:`WIND_FEATURES`, or None for geometry only.

    Returns:
        :data:`GEOMETRY_FEATURES` columns, then :data:`WIND_FEATURES` when
        ``wind`` is given; all finite.
    """
    geometry = geometry_features(context, index)
    if wind is None:
        return geometry

    # Flat node index g·N + n is also the row of the flattened window wind.
    source = rearrange(wind, "g n c -> (g n) c")[index[0]]
    u, v = source[:, 0], source[:, 1]
    distance = geometry[:, _DISTANCE]
    cos = edge_alignment(u, v, geometry[:, _SIN], geometry[:, _COS])

    # A calm or missing wind has no direction: its edges carry neither an along
    # nor a cross component. Self-loops have no bearing (sin = cos = 0), so they
    # get alignment 0 too, and distance 0 makes both distances 0.
    cos = torch.nan_to_num(cos, nan=0.0)
    sin = (1.0 - cos * cos).clamp_min(0.0).sqrt()
    speed = torch.nan_to_num(torch.hypot(u, v), nan=0.0)
    wind_columns = torch.stack([cos, distance * cos, distance * sin, speed], dim=1)

    return torch.cat([geometry, wind_columns.to(geometry.dtype)], dim=1)


def edge_alignment(u: Tensor, v: Tensor, sin: Tensor, cos: Tensor) -> Tensor:
    """``[E]`` cos θ per edge: ``geometry.alignment`` with one source and one
    destination per edge.

    ``alignment`` broadcasts ``[..., N_src]`` winds against ``[N_dst, N_src]``
    bearings; here each edge is its own leading axis with N_dst = N_src = 1, so
    the one definition of "upwind" is reused rather than written again.
    """
    out = alignment(u[:, None], v[:, None], sin[:, None, None], cos[:, None, None])

    return out.reshape(-1)
