"""What each edge carries: the columns of ``Edges.features`` (MODEL_PLAN §A.2).

An edge list answers two questions, each in its own class. *Which edges exist* is
the builder's job; *what those edges carry* is an :class:`EdgeFeatures`. The wind
can enter through either, independently: ``hourly_hard`` reads it to choose its
edges, and :class:`WindFeatures` reads it to describe any builder's edges.

Features are computed per edge that is on, never per pair, and without knowing
which builder put the edge in the list. That is what lets any decay combine with
any builder: a decay on a sparse graph gives exactly the full graph's weights
restricted to the same edges.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

import torch
from einops import rearrange
from torch import Tensor

from scripts.edges.base import GEOMETRY_FEATURES, geometry_features
from scripts.edges.geometry import alignment
from scripts.loader.batch import Batch, StaticContext

WIND_FEATURES = ("alignment", "along_km", "cross_km", "speed_ms")
"""The hourly columns :class:`WindFeatures` adds (D-035). They follow the source's
wind, like the edge's direction (``scripts.edges.geometry``, D-004):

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


class EdgeFeatures(ABC):
    """Computes what each edge of a batch carries.

    Attributes:
        names: the F column names, in order.
        reads_wind: the columns depend on ``batch.wind``.
    """

    names: ClassVar[tuple[str, ...]]
    reads_wind: ClassVar[bool]

    @abstractmethod
    def compute(
        self, context: StaticContext, index: Tensor, batch: Batch, steps: int
    ) -> Tensor:
        """``[E, F]`` float features of the edges ``index``, all finite.

        Args:
            context: the run's static geometry.
            index: ``[2, E]`` long, flat node indices g·N + n; row 0 source, row 1
                destination.
            batch: the batch the edges belong to.
            steps: T', graphs per sample.
        """


class GeometryFeatures(EdgeFeatures):
    """Distance (km) and bearing from source to destination: from the map alone,
    so an edge carries the same values in every hour (``wind_features=false``)."""

    names = GEOMETRY_FEATURES
    reads_wind = False

    def compute(
        self, context: StaticContext, index: Tensor, batch: Batch, steps: int
    ) -> Tensor:
        return geometry_features(context, index)


class WindFeatures(EdgeFeatures):
    """The geometry columns, then :data:`WIND_FEATURES`: how the source's wind at
    the graph's hour lines up with the edge (``wind_features=true``)."""

    names = GEOMETRY_FEATURES + WIND_FEATURES
    reads_wind = True

    def compute(
        self, context: StaticContext, index: Tensor, batch: Batch, steps: int
    ) -> Tensor:
        geometry = geometry_features(context, index)

        # Flat node index g·N + n is also the row of the flattened window wind.
        wind = rearrange(window_wind(batch, steps), "g n c -> (g n) c")
        u, v = wind[index[0]].unbind(dim=1)
        distance = geometry[:, _DISTANCE]
        cos = edge_alignment(u, v, geometry[:, _SIN], geometry[:, _COS])

        # A calm or missing wind has no direction: its edges carry neither an along
        # nor a cross component. Self-loops have no bearing (sin = cos = 0), so they
        # get alignment 0 too, and distance 0 makes both distances 0.
        # sin must be masked too: from the filled cos = 0 it would be 1, and the
        # edge would pass for a pure crosswind one.
        directed = ~torch.isnan(cos)
        cos = torch.nan_to_num(cos, nan=0.0)
        sin = torch.where(directed, (1.0 - cos * cos).clamp_min(0.0).sqrt(), 0.0)
        speed = torch.nan_to_num(torch.hypot(u, v), nan=0.0)
        columns = torch.stack([cos, distance * cos, distance * sin, speed], dim=1)

        return torch.cat([geometry, columns.to(geometry.dtype)], dim=1)


def window_wind(batch: Batch, steps: int) -> Tensor:
    """``[B·T', N, 2]`` u, v (m/s) of each graph's hour, graph g = b·T' + t.

    T' = 1 reads only the origin's slice (the last input hour), so a graph built
    at the origin never sees the wind of the hours before it; T' = L reads every
    input hour, each graph its own.
    """
    return rearrange(batch.wind[:, -steps:], "b t n c -> (b t) n c")


def edge_alignment(u: Tensor, v: Tensor, sin: Tensor, cos: Tensor) -> Tensor:
    """``[E]`` cos θ per edge: ``geometry.alignment`` with one source and one
    destination per edge.

    ``alignment`` broadcasts ``[..., N_src]`` winds against ``[N_dst, N_src]``
    bearings; here each edge is its own leading axis with N_dst = N_src = 1, so
    the one definition of "upwind" is reused rather than written again.
    """
    out = alignment(u[:, None], v[:, None], sin[:, None, None], cos[:, None, None])

    return out.reshape(-1)
