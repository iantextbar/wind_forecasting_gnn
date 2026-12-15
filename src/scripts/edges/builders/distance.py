"""``edges=distance_topk``: each destination's k nearest sources (ladder steps 2
and 3, D-037), with k matched to the wind graph's mean in-degree so that steps 2
and 5 compare graphs of the same size (D-025)."""

from __future__ import annotations

import logging

import torch

from scripts.edges.builders.pairs import FixedPairBuilder
from scripts.loader.batch import StaticContext

logger = logging.getLogger(__name__)


class DistanceTopK(FixedPairBuilder):
    """src → dst when src is among dst's ``k`` nearest other nodes.

    Every destination gets exactly k incoming edges besides its self-loop, so the
    mean in-degree is k. A node set smaller than k + 1 (the dev subset) links
    every pair, with a warning.

    Args:
        context: static geometry of the run's nodes.
        k: incoming edges per node, excluding the self-loop; from
            :func:`matched_k`.
        per_hour, reverse, wind_features: as :class:`~pairs.PairBuilder`.
            ``reverse`` gives each source its k nearest destinations instead.
    """

    def __init__(
        self,
        context: StaticContext,
        *,
        k: int,
        per_hour: bool = False,
        reverse: bool = False,
        wind_features: bool = False,
    ) -> None:
        super().__init__(
            context,
            nearest(context, k),
            per_hour=per_hour,
            reverse=reverse,
            wind_features=wind_features,
        )
        self.k = k


def nearest(context: StaticContext, k: int) -> torch.Tensor:
    """``[N_dst, N_src]`` bool, True for each destination's ``k`` nearest other
    nodes (great-circle distance; ties broken by node order)."""
    if k < 0:
        raise ValueError(f"k must be at least 0, not {k}")
    nodes = context.nodes
    if k > nodes - 1:
        logger.warning(
            "k = %d but only %d other nodes: every pair is linked", k, nodes - 1
        )
        k = nodes - 1

    distance = context.distance_km.clone()
    distance.fill_diagonal_(torch.inf)
    on = torch.zeros(nodes, nodes, dtype=torch.bool, device=distance.device)
    on.scatter_(1, distance.topk(k, dim=1, largest=False).indices, True)

    return on


def matched_k(target_in_degree: float, nodes: int) -> int:
    """k whose top-k graph has a mean in-degree within 1 of ``target_in_degree``.

    A top-k graph gives every node exactly k incoming edges besides its
    self-loop, so rounding is within 0.5; k is capped at ``nodes`` − 1.

    Args:
        target_in_degree: mean incoming edges per node, self-loop excluded, of the
            graph to match (the wind graph on the fit range,
            ``scripts.edges.builders.measure``).
        nodes: N.
    """
    if not target_in_degree >= 0:
        raise ValueError(f"target in-degree must be ≥ 0, not {target_in_degree}")

    return min(round(target_in_degree), nodes - 1)
