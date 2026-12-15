"""Edge lists, edge builders and edge decays: the graph contract (MODEL_PLAN §A, §C).

Why edge lists for the proposed model and dense matrices for the baselines
(MODEL_PLAN §A.1, D-006 and D-016 amendments of 2026-12-15)
-------------------------------------------------------------------------------
A graph layer costs (work per edge) × (edges it computes). A dense layer computes
all N² pairs and then blocks the ones that are off; an edge list computes only the
edges that are on, and pays for an index (16 bytes per edge) and for summing
messages edge by edge. Both are the same model: a blocked pair gets −∞ before the
softmax, exactly as a missing edge would. The choice is only about cost, and the
edge list wins when three conditions hold together:

1. the graph is sparse;
2. each edge needs expensive work (a vector, not one number);
3. the graph differs per sample and per hour, so nothing is shared across a batch.

The proposed model meets all three. (1) The wind makes it sparse: measured on gold
over 1,127 train hours (one per day; MODEL_PLAN §A.1, D-006), the hourly ERA5 hard
mask links a median 12.7% of node pairs (10th–90th percentile 10.7–19.9%), about
22 incoming edges per node, and the fixed prevailing-direction graph 10.9%. M3
re-measures both on gold, and §A.1 is corrected if they differ. (2) GATv2-style
attention builds a vector per edge from both nodes and the edge's features. (3) The
edges follow each origin's, or each input hour's, wind. The decay keeps this
sparsity: it weighs the edges that exist and adds none. Estimated activation
memory per attention layer (B = 32, N = 152, 4 heads × 64 channels, bf16, 12.7%
density): ~0.4 GB dense against ~0.05 GB as an edge list at T' = 1, and ~64 GB
(infeasible) against ~8 GB at T' = 168. M10 measures it and replaces the estimate.

The GNN baselines meet none of the three: their learned adjacencies are positive on
every pair (nothing to skip), each pair carries one scalar, and one ``[N, N]``
matrix serves every sample and hour, so a dense product A·X is fastest. They take
a fixed graph as ``dense_weights``. Only the decay's fully connected ablation has
nothing to skip: affordable at the origin, phase 7's choice per hour.

Conventions
-----------
PyG's: the B·T' graphs of a batch form one graph. Graph g = b·T' + t; node n of
graph g has flat index g·N + n, which is the order of
``rearrange(h, "b t n d -> (b t n) d")`` (:func:`flatten_nodes`). ``index`` row 0
is the source, row 1 the destination. Every node of every graph has exactly one
self-loop (D-005), so a node's own history always reaches it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar

import torch
from einops import rearrange
from torch import Tensor, nn

from scripts.loader.batch import Batch, StaticContext

FARM = "farm→farm"
GEOMETRY_FEATURES = ("distance_km", "sin_bearing", "cos_bearing")


@dataclass(frozen=True)
class Edges:
    """The edges of one relation for a batch, as a PyG edge list.

    Attributes:
        index: ``[2, E]`` long, flat node indices; row 0 source, row 1 destination
            (PyG ``edge_index``).
        features: ``[E, F]`` float, only for edges that are on (PyG ``edge_attr``).
        feature_names: ``F`` names, in column order.
        graphs: B·T'.
        nodes: N.
        steps: T', graphs per sample: 1 (the origin's graph) or L (one per hour).
    """

    index: Tensor
    features: Tensor
    feature_names: tuple[str, ...]
    graphs: int
    nodes: int
    steps: int = 1

    @property
    def samples(self) -> int:
        """B."""
        return self.graphs // self.steps

    @property
    def self_loop(self) -> Tensor:
        """``[E]`` bool, True on self-loops."""
        return self.index[0] == self.index[1]

    def feature(self, name: str) -> Tensor:
        """``[E]``, the column ``name`` of ``features``."""
        try:
            return self.features[:, self.feature_names.index(name)]
        except ValueError:
            raise KeyError(
                f"no edge feature {name!r}; have {self.feature_names}"
            ) from None

    def to_dense(self) -> Tensor:
        """``[B, T', N_dst, N_src]`` bool mask, for tests and inspection."""
        n = self.nodes
        graph, src, dst = self.index[0] // n, self.index[0] % n, self.index[1] % n
        mask = torch.zeros(
            self.graphs, n, n, dtype=torch.bool, device=self.index.device
        )
        mask[graph, dst, src] = True

        return rearrange(mask, "(b t) i j -> b t i j", t=self.steps)


Graph = Mapping[str, Edges]
"""Relation name (:data:`FARM`) → its edges (D-006: one entry per relation)."""


def flatten_nodes(h: Tensor) -> Tensor:
    """``[B, T', N, D]`` → ``[B·T'·N, D]``, row g·N + n for graph g = b·T' + t.

    The node order of :class:`Edges` ``index``; use it, never a hand-written
    reshape, so node features and edge lists cannot drift apart.
    """
    return rearrange(h, "b t n d -> (b t n) d")


def unflatten_nodes(h: Tensor, samples: int, steps: int) -> Tensor:
    """Inverse of :func:`flatten_nodes`: ``[B·T'·N, D]`` → ``[B, T', N, D]``."""
    return rearrange(h, "(b t n) d -> b t n d", b=samples, t=steps)


def self_loops(graphs: int, nodes: int, device: torch.device | str) -> Tensor:
    """``[2, graphs·nodes]`` long: one self-loop on every node of every graph."""
    flat = torch.arange(graphs * nodes, device=device)

    return torch.stack([flat, flat])


def geometry_features(context: StaticContext, index: Tensor) -> Tensor:
    """``[E, 3]`` float (:data:`GEOMETRY_FEATURES`) of the edges ``index``.

    Distance (km) and sine and cosine of the bearing from source to destination.
    A self-loop has no direction, so its bearing terms are 0, not NaN.
    """
    n = context.nodes
    src, dst = index[0] % n, index[1] % n
    sin = torch.nan_to_num(context.sin_bearing[dst, src], nan=0.0)
    cos = torch.nan_to_num(context.cos_bearing[dst, src], nan=0.0)

    return torch.stack([context.distance_km[dst, src], sin, cos], dim=1)


def check_edges(edges: Edges) -> None:
    """Raise ``ValueError`` unless ``edges`` keeps the contract: indices in range
    and inside one graph, exactly one self-loop on every node of every graph, no
    repeated edge, and one finite feature row per edge."""
    index, features = edges.index, edges.features
    total = edges.graphs * edges.nodes
    if index.dtype != torch.long or index.dim() != 2 or index.shape[0] != 2:
        raise ValueError(f"index: {index.dtype} {tuple(index.shape)}, not long [2, E]")
    if edges.steps < 1 or edges.graphs % edges.steps:
        raise ValueError(f"{edges.graphs} graphs are not a multiple of {edges.steps}")
    if index.numel() and (index.min() < 0 or index.max() >= total):
        raise ValueError(f"index outside 0..{total - 1}")
    if (index[0] // edges.nodes != index[1] // edges.nodes).any():
        raise ValueError("an edge joins two different graphs")
    if len(torch.unique(index[0] * total + index[1])) != index.shape[1]:
        raise ValueError("an edge is repeated")
    loops = torch.bincount(index[0][edges.self_loop], minlength=total)
    if (loops != 1).any():
        missing = int((loops == 0).sum())
        raise ValueError(f"{missing} of {total} nodes have no self-loop (D-005)")
    if features.shape != (index.shape[1], len(edges.feature_names)):
        raise ValueError(
            f"features {tuple(features.shape)} for {index.shape[1]} edges and "
            f"{len(edges.feature_names)} names"
        )
    if not torch.isfinite(features).all():
        raise ValueError("an edge feature is not finite")


class EdgeBuilder(nn.Module, ABC):
    """Decides which edges exist for a batch (config group ``edges``).

    Built as ``(context, **params)``. A subclass whose edges or features depend
    on ``batch.wind`` declares ``reads_wind = True`` in its class body; a
    fixed-graph consumer refuses it (:func:`dense_weights`).

    Attributes:
        reads_wind: the edges or their features read ``batch.wind``. A class
            attribute, so that a subclass's declaration is never hidden.

    Args:
        context: static geometry of the run's nodes.
        per_hour: one graph per input hour (T' = L) instead of one at the origin.
    """

    reads_wind: ClassVar[bool] = False

    def __init__(self, context: StaticContext, *, per_hour: bool = False) -> None:
        super().__init__()
        self.context = context
        self.per_hour = per_hour

    def steps(self, batch: Batch) -> int:
        """T' for ``batch``: L per hour, else 1."""
        return batch.x.shape[1] if self.per_hour else 1

    @abstractmethod
    def forward(self, batch: Batch) -> Graph:
        """The graph of ``batch``, one :class:`Edges` per relation."""


class EdgeDecay(nn.Module, ABC):
    """How much each edge counts (config group ``edges/decay``, D-035 amendment).

    The model applies the weight as a gate outside the softmax. Subclasses
    implement :meth:`weigh`; :meth:`forward` enforces the contract for all of
    them: the features they need are present, the shape is ``[E]``, and a
    self-loop weighs 1, so a node's own history is never decayed away.

    Attributes:
        required_features: edge features :meth:`weigh` reads. A decay that needs
            wind features lists them, and an edge set without them is refused.
    """

    required_features: ClassVar[tuple[str, ...]] = ()

    def forward(self, edges: Edges) -> Tensor:
        """``[E]`` weights in [0, 1]; exactly 1 on self-loops."""
        if missing := [
            f for f in self.required_features if f not in edges.feature_names
        ]:
            raise ValueError(
                f"{type(self).__name__} needs edge features {missing}; the edge "
                f"builder gives {edges.feature_names}"
            )
        weights = self.weigh(edges)
        if weights.shape != (edges.index.shape[1],):
            raise ValueError(
                f"weights {tuple(weights.shape)} for {edges.index.shape[1]} edges"
            )

        return torch.where(edges.self_loop, torch.ones_like(weights), weights)

    @abstractmethod
    def weigh(self, edges: Edges) -> Tensor:
        """``[E]`` weight of each edge in [0, 1], from its features only."""

    def learned_values(self) -> dict[str, float]:
        """Learned parameters by name in their physical units (e.g. ``ell_km``),
        for logging each epoch; empty for a fixed decay."""
        return {}


class NoEdges(EdgeBuilder):
    """``edges=none``: self-loops only, so each node sees only itself (ladder
    step 1). Features: :data:`GEOMETRY_FEATURES`, all 0 on a self-loop."""

    def forward(self, batch: Batch) -> Graph:
        steps = self.steps(batch)
        graphs = batch.size * steps
        index = self_loops(graphs, self.context.nodes, batch.x.device)
        edges = Edges(
            index=index,
            features=geometry_features(self.context, index),
            feature_names=GEOMETRY_FEATURES,
            graphs=graphs,
            nodes=self.context.nodes,
            steps=steps,
        )
        return {FARM: edges}


class NoDecay(EdgeDecay):
    """``edges/decay=none``: every edge weighs 1."""

    def weigh(self, edges: Edges) -> Tensor:
        return torch.ones(
            edges.index.shape[1], dtype=edges.features.dtype, device=edges.index.device
        )


def dense_weights(
    builder: EdgeBuilder, decay: EdgeDecay | None, context: StaticContext
) -> Tensor:
    """``[N_dst, N_src]`` float edge weights of a fixed graph, for the dense GNN
    baselines: the decay's weight where the builder puts an edge, 0 elsewhere.

    The builder must not read the wind: its graph then differs per hour, and a
    baseline takes one matrix for every sample and hour (§A.1).

    The weights carry the decay's gradient, so a learned decay trains through
    the matrix. A model with a learned decay calls this in ``forward``: a matrix
    computed once in ``__init__`` would hold one autograd graph for every step.
    """
    if builder.reads_wind:
        raise ValueError(
            f"{type(builder).__name__} reads the hourly wind; a fixed-graph "
            "consumer needs a builder whose graph does not change with time"
        )

    # The fixed edges carry no gradient; the decay's weights must, or a learned
    # decay would keep its initial parameters with no warning.
    with torch.no_grad():
        edges = builder(_probe_batch(context))[FARM]
    if decay is None:
        weights = torch.ones(edges.index.shape[1], device=edges.index.device)
    else:
        weights = decay(edges)

    first = edges.index[0] < context.nodes  # graph 0; all are equal
    src, dst = edges.index[0][first], edges.index[1][first]
    dense = torch.zeros(context.nodes, context.nodes, device=edges.index.device)
    dense[dst, src] = weights[first].to(dense.dtype)

    return dense


def _probe_batch(context: StaticContext) -> Batch:
    """One sample, one hour, no channels, NaN wind: enough for a fixed builder."""
    n, device = context.nodes, context.distance_km.device
    empty = torch.zeros(1, 0, n, device=device)

    return Batch(
        origin=torch.zeros(1, dtype=torch.long, device=device),
        x=torch.zeros(1, 1, n, 0, device=device),
        exists=torch.ones(1, 1, n, dtype=torch.bool, device=device),
        wind=torch.full((1, 1, n, 2), torch.nan, device=device),
        calendar=torch.zeros(1, 1, 0, device=device),
        y=empty,
        y_mask=empty.bool(),
    )
