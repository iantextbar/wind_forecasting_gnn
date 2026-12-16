"""``edges=full``: every ordered pair within a region (ladder steps 3 and 6's
fully connected ablation, D-035 amendment). No pair of a region is skipped, so it
is the costly case of MODEL_PLAN §A.1: affordable at the origin (T' = 1), not per
hour."""

from __future__ import annotations

import torch

from scripts.edges.builders.pairs import FixedPairBuilder
from scripts.loader.batch import StaticContext


class FullGraph(FixedPairBuilder):
    """Every source reaches every destination it may link to (every node of its
    region, or every node with ``per_region=false``); a decay decides how much.

    ``reverse`` changes nothing here (the reverse of every pair is every pair);
    it is accepted so that every builder takes the same options.

    Args:
        context: static geometry of the run's nodes.
        per_hour, per_region, reverse, wind_features: as :class:`~pairs.PairBuilder`.
    """

    def __init__(
        self,
        context: StaticContext,
        *,
        per_hour: bool = False,
        per_region: bool = True,
        reverse: bool = False,
        wind_features: bool = False,
    ) -> None:
        on = torch.ones(
            context.nodes,
            context.nodes,
            dtype=torch.bool,
            device=context.distance_km.device,
        )
        super().__init__(
            context,
            on,
            per_hour=per_hour,
            per_region=per_region,
            reverse=reverse,
            wind_features=wind_features,
        )
