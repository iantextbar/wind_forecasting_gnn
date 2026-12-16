"""``edges=hourly_hard``: the hourly ERA5 hard mask (ladder steps 5 and 6, D-035).
The edge src → dst is on when, at that graph's hour, the source's wind blows
toward the destination; calm or missing wind leaves only the self-loop."""

from __future__ import annotations

import math

from torch import Tensor

from scripts.edges.builders.pairs import WindPairBuilder
from scripts.edges.geometry import alignment
from scripts.loader.batch import StaticContext


class HourlyHard(WindPairBuilder):
    """src → dst when dst lies within ``max_angle_deg`` of where src's wind blows
    to at the graph's hour (the origin's at T' = 1, each input hour's at T' = L).

    The 45° of D-004 is the same rule as the prevailing graph's, so steps 4 and 5
    differ only in which wind decides.

    Args:
        context: static geometry of the run's nodes.
        max_angle_deg: largest angle between the source's wind and the bearing
            source → destination for the edge to be on.
        chunk_graphs: graphs decided at once; bounds the working memory to about
            ``chunk_graphs`` · N² alignment numbers.
        per_hour, per_region, reverse, wind_features: as :class:`~pairs.PairBuilder`.
    """

    def __init__(
        self,
        context: StaticContext,
        *,
        max_angle_deg: float,
        chunk_graphs: int,
        per_hour: bool = False,
        per_region: bool = True,
        reverse: bool = False,
        wind_features: bool = False,
    ) -> None:
        super().__init__(
            context,
            chunk_graphs=chunk_graphs,
            per_hour=per_hour,
            per_region=per_region,
            reverse=reverse,
            wind_features=wind_features,
        )
        self.max_angle_deg = max_angle_deg
        self.min_alignment = math.cos(math.radians(max_angle_deg))

    def pairs(self, wind: Tensor) -> Tensor:
        cos = alignment(
            wind[..., 0],
            wind[..., 1],
            self.context.sin_bearing,
            self.context.cos_bearing,
        )

        # A calm source (0/0) or a missing wind gives NaN, which compares False.
        return cos >= self.min_alignment
