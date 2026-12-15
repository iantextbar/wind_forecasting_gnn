"""The edge contract: Edges, check_edges, flat order, none builder and decay."""

from __future__ import annotations

import inspect

import pytest
import torch
from einops import rearrange

import scripts.edges.base as edges_base
from scripts.edges.base import (
    FARM,
    GEOMETRY_FEATURES,
    EdgeBuilder,
    EdgeDecay,
    Edges,
    NoDecay,
    NoEdges,
    check_edges,
    dense_weights,
    flatten_nodes,
    self_loops,
    unflatten_nodes,
)
from scripts.loader.batch import Batch, Dims, StaticContext
from scripts.loader.stats import fit_stats

B, T, N = 2, 2, 3


def edges_from_mask(mask: torch.Tensor) -> Edges:
    """``[B, T', N_dst, N_src]`` bool → Edges, by the documented flat rule."""
    samples, steps, nodes, _ = mask.shape
    b, t, dst, src = torch.nonzero(mask, as_tuple=True)
    graph = b * steps + t
    index = torch.stack([graph * nodes + src, graph * nodes + dst])

    return Edges(
        index=index,
        features=torch.zeros(index.shape[1], 0),
        feature_names=(),
        graphs=samples * steps,
        nodes=nodes,
        steps=steps,
    )


def hand_mask() -> torch.Tensor:
    """2 samples × 2 hours × 3 nodes: self-loops plus a different edge set in
    each graph (``[dst, src]``)."""
    mask = torch.eye(N, dtype=torch.bool).repeat(B, T, 1, 1)
    mask[0, 0, 1, 0] = True  # sample 0, hour 0: 0 → 1
    mask[0, 1, 2, 1] = True  # sample 0, hour 1: 1 → 2
    mask[1, 0, 0, 2] = True  # sample 1, hour 0: 2 → 0
    mask[1, 1, 1, 0] = mask[1, 1, 2, 0] = True  # sample 1, hour 1: 0 → 1, 0 → 2
    return mask


@pytest.fixture(scope="module")
def context(synthetic_view, tune_ranges, stats_config) -> StaticContext:
    stats = fit_stats(synthetic_view, tune_ranges.fit, stats_config)
    return StaticContext.build(synthetic_view, stats)


def batch_for(context: StaticContext, samples: int = B, lookback: int = T) -> Batch:
    n = context.nodes
    return Batch(
        origin=torch.arange(samples),
        x=torch.zeros(samples, lookback, n, 1),
        exists=torch.ones(samples, lookback, n, dtype=torch.bool),
        wind=torch.full((samples, lookback, n, 2), torch.nan),
        calendar=torch.zeros(samples, lookback, 4),
        y=torch.zeros(samples, 3, n),
        y_mask=torch.ones(samples, 3, n, dtype=torch.bool),
    )


def test_to_dense_round_trips_a_hand_made_mask():
    mask = hand_mask()

    edges = edges_from_mask(mask)

    check_edges(edges)
    assert torch.equal(edges.to_dense(), mask)
    assert edges.samples == B and edges.graphs == B * T


def test_flat_index_is_graph_times_nodes_plus_node():
    edges = edges_from_mask(hand_mask())
    # Sample 1, hour 0 is graph 2: its edge 2 → 0 is flat (2·3 + 2) → (2·3 + 0).
    assert [8, 6] in edges.index.T.tolist()

    # Node features flattened with the einops pattern land on those indices.
    h = torch.zeros(B, T, N, 3)
    for b in range(B):
        for t in range(T):
            for n in range(N):
                h[b, t, n] = torch.tensor([b, t, n])
    flat = flatten_nodes(h)
    for g in range(B * T):
        for n in range(N):
            assert flat[g * N + n].tolist() == [g // T, g % T, n]
    assert torch.equal(flat, rearrange(h, "b t n d -> (b t n) d"))
    assert torch.equal(unflatten_nodes(flat, B, T), h)

    # A message along each edge reads the source's row: graphs never mix.
    src, dst = edges.index
    assert torch.equal(flat[src, :2], flat[dst, :2])


def test_check_edges_rejects_a_missing_self_loop():
    mask = hand_mask()
    mask[1, 0, 2, 2] = False

    with pytest.raises(ValueError, match="1 of 12 nodes have no self-loop"):
        check_edges(edges_from_mask(mask))


@pytest.mark.parametrize("fault", ["cross_graph", "repeated", "out_of_range", "nan"])
def test_check_edges_rejects_broken_lists(fault):
    edges = edges_from_mask(hand_mask())
    index, features = edges.index, torch.zeros(edges.index.shape[1], 1)
    if fault == "cross_graph":
        index = torch.cat([index, torch.tensor([[0], [N]])], dim=1)
        features = torch.zeros(index.shape[1], 1)
    elif fault == "repeated":
        index = torch.cat([index, index[:, -1:]], dim=1)
        features = torch.zeros(index.shape[1], 1)
    elif fault == "out_of_range":
        index = index.clone()
        index[0, -1] = B * T * N
    else:
        features[0, 0] = torch.nan

    with pytest.raises(ValueError):
        check_edges(Edges(index, features, ("f",), edges.graphs, N, T))


@pytest.mark.parametrize("per_hour", [False, True])
def test_none_builder_gives_only_self_loops(context, per_hour):
    batch = batch_for(context)
    builder = NoEdges(context, per_hour=per_hour)

    edges = builder(batch)[FARM]

    check_edges(edges)
    steps = T if per_hour else 1
    assert edges.steps == steps and edges.graphs == B * steps
    assert edges.feature_names == GEOMETRY_FEATURES
    assert torch.equal(
        edges.to_dense(),
        torch.eye(context.nodes, dtype=torch.bool).repeat(B, steps, 1, 1),
    )
    assert torch.equal(edges.features, torch.zeros_like(edges.features))
    assert not builder.reads_wind


def test_none_decay_and_the_self_loop_rule(context):
    edges = NoEdges(context)(batch_for(context))[FARM]

    assert torch.equal(NoDecay()(edges), torch.ones(edges.index.shape[1]))

    class Half(EdgeDecay):
        def weigh(self, edges):
            return torch.full((edges.index.shape[1],), 0.5)

    mask = hand_mask()
    hand = edges_from_mask(mask)
    weights = Half()(hand)
    assert (weights[hand.self_loop] == 1).all()
    assert (weights[~hand.self_loop] == 0.5).all()
    assert Half().learned_values() == {}


def test_a_decay_refuses_edges_without_its_features(context):
    class Windy(EdgeDecay):
        required_features = ("alignment",)

        def weigh(self, edges):
            return edges.feature("alignment").clamp(0, 1)

    edges = NoEdges(context)(batch_for(context))[FARM]

    with pytest.raises(ValueError, match="needs edge features \\['alignment'\\]"):
        Windy()(edges)


def test_dense_weights_of_the_none_graph_is_the_identity(context):
    weights = dense_weights(NoEdges(context), NoDecay(), context)

    assert torch.equal(weights, torch.eye(context.nodes))


def test_dense_weights_refuses_a_builder_declaring_it_reads_wind(context):
    # Declared in the class body, as a real wind builder does: an instance
    # attribute set in EdgeBuilder.__init__ must not hide it.
    class Hourly(NoEdges):
        reads_wind = True

    with pytest.raises(ValueError, match="reads the hourly wind"):
        dense_weights(Hourly(context), None, context)


def test_dense_weights_pass_the_gradient_to_a_learned_decay(context):
    class Full(EdgeBuilder):
        def forward(self, batch):
            n = self.context.nodes
            return {FARM: edges_from_mask(torch.ones(1, 1, n, n, dtype=torch.bool))}

    class Learned(EdgeDecay):
        def __init__(self):
            super().__init__()
            self.logit = torch.nn.Parameter(torch.tensor(0.0))

        def weigh(self, edges):
            return torch.sigmoid(self.logit).expand(edges.index.shape[1])

    decay = Learned()

    weights = dense_weights(Full(context), decay, context)
    weights.sum().backward()

    eye = torch.eye(context.nodes, dtype=torch.bool)
    assert (weights[eye] == 1).all() and torch.allclose(
        weights[~eye], torch.tensor(0.5)
    )
    assert decay.logit.grad is not None and decay.logit.grad != 0


def test_static_context_matches_gold(context, synthetic_view):
    distance = torch.as_tensor(synthetic_view.array("static/distance_km"))

    assert context.node_ids == synthetic_view.node_ids
    assert torch.equal(context.distance_km, distance)
    assert context.region_names == ("Nordeste", "Sul")
    assert torch.isnan(context.sin_bearing.diagonal()).all()
    off = ~torch.eye(context.nodes, dtype=torch.bool)
    norm = context.sin_bearing[off] ** 2 + context.cos_bearing[off] ** 2
    assert torch.allclose(norm, torch.ones_like(norm))
    assert torch.isfinite(context.prevailing_from_deg).all()


def test_batch_check(context):
    dims = Dims(nodes=context.nodes, features=1, lookback=T, horizon=3, calendar=4)
    batch = batch_for(context)

    batch.check(dims)
    with pytest.raises(ValueError, match="batch.x: shape"):
        batch.check(Dims(context.nodes, 2, T, 3, 4))


def test_module_docstring_states_why_edge_lists():
    doc = inspect.getdoc(edges_base)

    for fact in ("12.7%", "10.9%", "1,127 train hours", "MODEL_PLAN §A.1", "dense"):
        assert fact in doc


def test_self_loops_shape():
    loops = self_loops(3, 4, "cpu")
    assert loops.shape == (2, 12) and torch.equal(loops[0], loops[1])
