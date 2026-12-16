"""``edges=distance_topk``: each destination's k nearest sources (ladder steps 2
and 3, D-037), with k matched to the wind graph's mean in-degree so that steps 2
and 5 compare graphs of the same size (D-025)."""

from __future__ import annotations

import logging
from collections.abc import Mapping

import torch

from scripts.edges.builders.pairs import FixedPairBuilder, allowed_pairs
from scripts.loader.batch import StaticContext

logger = logging.getLogger(__name__)


class DistanceTopK(FixedPairBuilder):
    """src → dst when src is among dst's ``k`` nearest other nodes, chosen within
    dst's region when ``per_region``.

    Every destination gets exactly k incoming edges besides its self-loop. One
    with fewer than k nodes to choose from links to all of them, with a warning.

    Args:
        context: static geometry of the run's nodes.
        k: incoming edges per node, excluding the self-loop; from
            :func:`matched_k`. One number, or one per region name: the regions
            differ a lot in size, so a shared k would give the small one a far
            denser graph than the wind graph it is matched to.
        per_hour, per_region, reverse, wind_features: as
            :class:`~pairs.PairBuilder`.
            ``reverse`` gives each source its k nearest destinations instead.
    """

    def __init__(
        self,
        context: StaticContext,
        *,
        k: int | Mapping[str, int],
        per_hour: bool = False,
        per_region: bool = True,
        reverse: bool = False,
        wind_features: bool = False,
    ) -> None:
        super().__init__(
            context,
            nearest(
                context,
                neighbours_per_node(context, k, per_region),
                allowed_pairs(context, per_region),
            ),
            per_hour=per_hour,
            per_region=per_region,
            reverse=reverse,
            wind_features=wind_features,
        )
        self.k = k


def neighbours_per_node(
    context: StaticContext, k: int | Mapping[str, int], per_region: bool
) -> torch.Tensor:
    """``[N]`` long, each destination's k: ``k`` itself, or its region's entry."""
    device = context.region.device
    if not isinstance(k, Mapping):
        return torch.full((context.nodes,), k, dtype=torch.long, device=device)

    if not per_region:
        raise ValueError(
            "a k per region is matched to per-region graphs; with per_region=false "
            "give one k, matched to the pooled graph"
        )
    if missing := sorted(set(context.region_names) - set(k)):
        raise ValueError(f"no k for regions {missing}; k has {sorted(k)}")
    by_region = torch.tensor(
        [k[name] for name in context.region_names], dtype=torch.long, device=device
    )

    return by_region[context.region]


def nearest(
    context: StaticContext, k: torch.Tensor, allowed: torch.Tensor
) -> torch.Tensor:
    """``[N_dst, N_src]`` bool, True for each destination's ``k`` (``[N]``) nearest
    other nodes among those ``allowed`` (great-circle distance; ties broken by
    node order)."""
    if (k < 0).any():
        raise ValueError(f"k must be at least 0, not {int(k.min())}")

    candidates = allowed.clone()
    candidates.fill_diagonal_(False)
    available = candidates.sum(dim=1)
    taken = torch.minimum(k, available)
    if (short := taken < k).any():
        logger.warning(
            "%d nodes have fewer than k other nodes to choose from: each is linked "
            "to all of them",
            int(short.sum()),
        )

    distance = context.distance_km.masked_fill(~candidates, torch.inf)
    width = int(taken.max())
    # A stable sort, not topk: topk breaks ties arbitrarily, and differently on
    # CPU and CUDA.
    order = distance.argsort(dim=1, stable=True)[:, :width]
    keep = torch.arange(width, device=taken.device)[None, :] < taken[:, None]
    on = torch.zeros_like(candidates)
    on.scatter_(1, order, keep)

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
