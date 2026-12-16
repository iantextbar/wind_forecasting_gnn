"""What every M3 builder shares: one on/off decision per ordered pair, turned into
a PyG edge list with self-loops, the ``reverse`` option and configured features.

A builder decides which pairs are on with one boolean per pair (one alignment
number per pair for the hourly wind, chunked over graphs); only the edges that are
on then get features, so a ``[B, T', N, N, F]`` tensor is never built
(MODEL_PLAN §A.1, §E M3).
"""

from __future__ import annotations

import logging
from abc import abstractmethod
from collections.abc import Iterator

import torch
from torch import Tensor

from scripts.edges.base import FARM, EdgeBuilder, EdgeDecay, Edges, Graph, _probe_batch
from scripts.edges.builders.features import (
    EdgeFeatures,
    GeometryFeatures,
    WindFeatures,
    window_wind,
)
from scripts.loader.batch import Batch, StaticContext

logger = logging.getLogger(__name__)


class PairBuilder(EdgeBuilder):
    """A builder that switches each ordered pair on or off.

    Which edges exist is the subclass's answer, in :meth:`index`, within the pairs
    that ``allowed`` permits (``[N_dst, N_src]`` bool). What those edges carry is
    the answer of ``features``, an :class:`~features.EdgeFeatures`. This class puts
    the two together and applies ``reverse``.

    Args:
        context: static geometry of the run's nodes.
        per_hour: one graph per input hour (T' = L) instead of the origin's.
        per_region: build each region's graph on its own, with no edge between
            regions (``src/notebooks/16_cross_region.ipynb``). Off links any two
            nodes, for the cross-region sensitivity run.
        reverse: flip every edge except self-loops (j → i for each i → j), the
            control that tests whether the direction matters (D-037).
        wind_features: the edges carry :class:`~features.WindFeatures` (D-035)
            instead of :class:`~features.GeometryFeatures`. Off for ladder steps
            1–4, so they use no hourly weather.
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
        super().__init__(context, per_hour=per_hour)
        self.register_buffer(
            "allowed", allowed_pairs(context, per_region), persistent=False
        )
        self.reverse = reverse
        self.features: EdgeFeatures = (
            WindFeatures() if wind_features else GeometryFeatures()
        )
        # Either part can bring the hourly wind in: the edges, which the class
        # declares, or their features. A fixed-graph consumer must refuse both
        # (`dense_weights`).
        self.reads_wind = type(self).reads_wind or self.features.reads_wind

    def forward(self, batch: Batch) -> Graph:
        steps = self.steps(batch)

        index = self.index(batch, steps)
        if self.reverse:
            index = index.flip(0)
        edges = Edges(
            index=index,
            features=self.features.compute(self.context, index, batch, steps),
            feature_names=self.features.names,
            graphs=batch.size * steps,
            nodes=self.context.nodes,
            steps=steps,
        )
        logger.debug(
            "%s: %d edges over %d graphs of %d nodes",
            type(self).__name__,
            index.shape[1],
            edges.graphs,
            self.context.nodes,
        )
        return {FARM: edges}

    @abstractmethod
    def index(self, batch: Batch, steps: int) -> Tensor:
        """``[2, E]`` long flat edges of the batch's B·``steps`` graphs, forward
        direction, one self-loop per node."""


class FixedPairBuilder(PairBuilder):
    """A builder whose edges are the same in every graph: decided once from the
    static context, then repeated over the batch's graphs.

    Args:
        context: static geometry of the run's nodes.
        on: ``[N_dst, N_src]`` bool, True where the edge src → dst is on; the
            diagonal is ignored (self-loops are always added).
        **options: ``per_hour``, ``per_region``, ``reverse``, ``wind_features``
            (:class:`PairBuilder`).
    """

    def __init__(self, context: StaticContext, on: Tensor, **options: bool) -> None:
        super().__init__(context, **options)
        if on.shape != (context.nodes, context.nodes) or on.dtype != torch.bool:
            raise ValueError(f"on: {on.dtype} {tuple(on.shape)}, not bool [N, N]")

        on = on & self.allowed
        on = on | torch.eye(context.nodes, dtype=torch.bool, device=on.device)
        dst, src = torch.nonzero(on, as_tuple=True)
        # A buffer, so the graph moves with the module to the model's device.
        self.register_buffer("one_graph", torch.stack([src, dst]), persistent=False)
        logger.info(
            "%s: %.1f%% of %d ordered pairs on",
            type(self).__name__,
            100 * share_on(on),
            context.nodes * (context.nodes - 1),
        )

    def index(self, batch: Batch, steps: int) -> Tensor:
        graphs = batch.size * steps
        offset = torch.arange(graphs, device=self.one_graph.device) * self.context.nodes

        return (self.one_graph[:, None, :] + offset[None, :, None]).reshape(2, -1)


class WindPairBuilder(PairBuilder):
    """A builder whose edges follow each graph's hourly wind.

    Which pairs are on is decided in chunks of ``chunk_graphs`` graphs, so the
    working memory holds about ``chunk_graphs`` · N² alignment numbers however
    long the window (MODEL_PLAN §E M3: about 0.5 GB per batch at T' = 168).
    """

    reads_wind = True

    def __init__(
        self, context: StaticContext, *, chunk_graphs: int, **options: bool
    ) -> None:
        super().__init__(context, **options)
        if chunk_graphs < 1:
            raise ValueError(f"chunk_graphs must be at least 1, not {chunk_graphs}")
        self.chunk_graphs = chunk_graphs

    @abstractmethod
    def pairs(self, wind: Tensor) -> Tensor:
        """``[G, N_dst, N_src]`` bool from ``wind`` ``[G, N, 2]`` (u, v in m/s)
        of each graph's hour; the diagonal is ignored."""

    def index(self, batch: Batch, steps: int) -> Tensor:
        wind = window_wind(batch, steps)
        nodes = self.context.nodes
        eye = torch.eye(nodes, dtype=torch.bool, device=wind.device)

        parts = []
        for first, chunk in _chunks(wind, self.chunk_graphs):
            on = (self.pairs(chunk) & self.allowed) | eye
            graph, dst, src = torch.nonzero(on, as_tuple=True)
            flat = (graph + first) * nodes
            parts.append(torch.stack([flat + src, flat + dst]))

        return torch.cat(parts, dim=1)


def allowed_pairs(context: StaticContext, per_region: bool) -> Tensor:
    """``[N_dst, N_src]`` bool, True where a builder may put the edge src → dst:
    nodes of the same region when ``per_region``, else any two nodes."""
    if not per_region:
        return torch.ones(
            context.nodes,
            context.nodes,
            dtype=torch.bool,
            device=context.region.device,
        )

    return context.region[:, None] == context.region[None, :]


def share_on(on: Tensor) -> float:
    """Share of ordered pairs i ≠ j that are on in ``on`` ``[..., N, N]``."""
    nodes = on.shape[-1]
    if nodes < 2:
        return 0.0
    off_diagonal = ~torch.eye(nodes, dtype=torch.bool, device=on.device)

    return float((on & off_diagonal).sum()) / (
        on[..., 0, 0].numel() * nodes * (nodes - 1)
    )


def _chunks(wind: Tensor, size: int) -> Iterator[tuple[int, Tensor]]:
    """``(first graph, wind[first : first + size])`` over the graph axis."""
    for first in range(0, wind.shape[0], size):
        yield first, wind[first : first + size]


def check_pairing(builder: EdgeBuilder, decay: EdgeDecay | None) -> None:
    """Raise ``ValueError`` when ``decay`` needs edge features ``builder`` does
    not attach (e.g. a wind decay with ``wind_features=false``), at build time
    rather than at the first batch (MODEL_PLAN §A.2)."""
    if decay is None:
        return
    with torch.no_grad():
        names = builder(_probe_batch(builder.context))[FARM].feature_names
    if missing := [f for f in decay.required_features if f not in names]:
        raise ValueError(
            f"{type(decay).__name__} needs edge features {missing}; "
            f"{type(builder).__name__} gives {names}"
        )
