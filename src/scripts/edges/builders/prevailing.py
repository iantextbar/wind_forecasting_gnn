"""``edges=prevailing``: the fixed prevailing-direction graph (ladder step 4,
D-004). One graph from each source's usual wind, which needs no weather data, so
only the part of the hourly graph that changes hour to hour can beat it."""

from __future__ import annotations

import math

import torch

from scripts.edges.builders.pairs import FixedPairBuilder
from scripts.edges.geometry import alignment, wind_from_direction
from scripts.loader.batch import StaticContext


class PrevailingDirection(FixedPairBuilder):
    """src → dst when dst lies within ``max_angle_deg`` of where src's prevailing
    wind blows to (D-004, 2026-12-05: SIGEL's direction, else the fit-range ERA5
    stand-in in ``context.prevailing_from_deg``).

    Args:
        context: static geometry of the run's nodes.
        max_angle_deg: largest angle between the source's prevailing wind and
            the bearing source → destination for the edge to be on.
        per_hour, per_region, reverse, wind_features: as :class:`~pairs.PairBuilder`.
    """

    def __init__(
        self,
        context: StaticContext,
        *,
        max_angle_deg: float,
        per_hour: bool = False,
        per_region: bool = True,
        reverse: bool = False,
        wind_features: bool = False,
    ) -> None:
        super().__init__(
            context,
            downwind(context, max_angle_deg),
            per_hour=per_hour,
            per_region=per_region,
            reverse=reverse,
            wind_features=wind_features,
        )
        self.max_angle_deg = max_angle_deg


def downwind(context: StaticContext, max_angle_deg: float) -> torch.Tensor:
    """``[N_dst, N_src]`` bool: dst within ``max_angle_deg`` of src's prevailing
    wind's direction of travel; False on the diagonal (no bearing there)."""
    from_deg = context.prevailing_from_deg.detach().cpu().double().numpy()
    u, v = (
        torch.as_tensor(c, dtype=torch.float32, device=context.sin_bearing.device)
        for c in wind_from_direction(from_deg)
    )

    cos = alignment(u, v, context.sin_bearing, context.cos_bearing)

    # NaN (no bearing, or no direction) compares False: no edge.
    return cos >= math.cos(math.radians(max_angle_deg))
