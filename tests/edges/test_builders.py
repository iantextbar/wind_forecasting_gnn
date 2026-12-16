"""The M3 edge builders: contract, direction, separation from the decays, cost."""

from __future__ import annotations

import ast
import dataclasses
import itertools
from pathlib import Path

import numpy as np
import pytest
import torch
from edges.support import (
    BUILDERS,
    DECAYS,
    FIXED,
    batch,
    blowing_from,
    builder,
    decay,
    keyed,
    line_context,
    mixed_wind,
    yaml_node,
)
from torch.utils._python_dispatch import TorchDispatchMode

import scripts.edges.builders as builders_package
import scripts.edges.decay as decay_package
from scripts.conf import check_target
from scripts.conf.schema import INJECTED
from scripts.edges.base import FARM, GEOMETRY_FEATURES, check_edges, dense_weights
from scripts.edges.builders import WIND_FEATURES, DistanceTopK, matched_k
from scripts.edges.builders.distance import nearest
from scripts.edges.builders.measure import (
    density,
    hourly_counts,
    mean_in_degree,
    wind_batch,
)
from scripts.loader.batch import StaticContext

WEST, MIDDLE, EAST = 0, 1, 2
EASTERLY = 90.0  # blowing from the east, toward the west


@pytest.fixture(scope="module")
def line():
    """Three nodes on a parallel, ~55 km apart, west to east."""
    return line_context([-36.0, -35.5, -35.0])


def pairs_on(edges, sample=0, step=0) -> set[tuple[int, int]]:
    """(source, destination) node pairs on in one graph, self-loops left out."""
    mask = edges.to_dense()[sample, step]
    return {(s, d) for d, s in torch.nonzero(mask).tolist() if s != d}


# --- contract ------------------------------------------------------------------


@pytest.mark.parametrize("name", BUILDERS)
def test_yaml_matches_the_builders_signature(name):
    check_target(yaml_node("edges", name), "edges", INJECTED["edges"])


@pytest.mark.parametrize(
    ("name", "per_hour", "reverse", "wind_features"),
    [
        (name, per_hour, reverse, wind)
        for name in BUILDERS[1:]
        for per_hour, reverse, wind in itertools.product([False, True], repeat=3)
    ],
)
def test_every_output_passes_check_edges(
    context, gold_batch, name, per_hour, reverse, wind_features
):
    made = builder(
        name, context, per_hour=per_hour, reverse=reverse, wind_features=wind_features
    )

    for source in (gold_batch, batch(mixed_wind(2, 5, context.nodes))):
        edges = made(source)[FARM]
        check_edges(edges)
        steps = source.x.shape[1] if per_hour else 1
        assert edges.steps == steps and edges.graphs == source.size * steps
        expected = GEOMETRY_FEATURES + (WIND_FEATURES if wind_features else ())
        assert edges.feature_names == expected


def test_reads_wind_is_declared(context):
    assert builder("hourly_hard", context).reads_wind
    for name in FIXED:
        assert not builder(name, context).reads_wind
    for name in FIXED[1:]:
        assert builder(name, context, wind_features=True).reads_wind
        assert not type(builder(name, context, wind_features=True)).reads_wind


@pytest.mark.parametrize("wind_features", [False, True])
@pytest.mark.parametrize("name", BUILDERS[1:])
def test_a_builder_reads_wind_if_its_edges_or_its_features_do(
    context, name, wind_features
):
    made = builder(name, context, wind_features=wind_features)
    edges_follow_the_wind = name not in FIXED

    assert made.reads_wind == (edges_follow_the_wind or wind_features)
    if made.reads_wind:
        # `hourly_hard` without wind features is the case to watch: accepted
        # here, it would give a baseline a graph of self-loops only.
        with pytest.raises(ValueError, match="reads the hourly wind"):
            dense_weights(made, None, context)


# --- direction -----------------------------------------------------------------


def test_an_easterly_wind_points_edges_east_to_west(line):
    wind = blowing_from(EASTERLY, 8.0, (1, 1, 3))
    hourly = builder("hourly_hard", line)
    prevailing = builder("prevailing", line)  # every node's wind from 90°

    for made in (hourly, prevailing):
        edges = made(batch(wind))[FARM]
        assert pairs_on(edges) == {(EAST, MIDDLE), (MIDDLE, WEST), (EAST, WEST)}


def test_reverse_flips_every_edge_but_the_self_loops(line):
    wind = blowing_from(EASTERLY, 8.0, (1, 1, 3))

    for name in ("hourly_hard", "prevailing"):
        edges = builder(name, line, reverse=True)(batch(wind))[FARM]
        check_edges(edges)
        assert pairs_on(edges) == {(MIDDLE, EAST), (WEST, MIDDLE), (WEST, EAST)}


def test_the_wind_features_describe_the_edge(line):
    wind = blowing_from(EASTERLY, 8.0, (1, 1, 3))

    edges = builder("hourly_hard", line, wind_features=True)(batch(wind))[FARM]

    column = keyed(edges)[(EAST, WEST)]
    distance = float(line.distance_km[WEST, EAST])
    assert edges.feature("alignment")[column] == pytest.approx(1.0, abs=1e-3)
    assert edges.feature("along_km")[column] == pytest.approx(distance, rel=1e-3)
    assert edges.feature("cross_km")[column] == pytest.approx(0.0, abs=distance * 0.05)
    assert edges.feature("speed_ms")[column] == pytest.approx(8.0)
    loops = edges.self_loop
    for name in ("alignment", "along_km", "cross_km"):
        assert (edges.feature(name)[loops] == 0).all()


@pytest.mark.parametrize("calm", [0.0, torch.nan], ids=["calm", "nan"])
def test_an_edge_without_a_wind_direction_has_no_along_or_cross_distance(line, calm):
    wind = torch.full((1, 1, 3, 2), calm)

    edges = builder("full", line, wind_features=True)(batch(wind))[FARM]

    assert (~edges.self_loop).any()
    for name in WIND_FEATURES:
        assert (edges.feature(name) == 0).all(), name


@pytest.mark.parametrize("per_hour", [False, True])
@pytest.mark.parametrize("calm", [0.0, torch.nan], ids=["calm", "nan"])
def test_calm_or_missing_wind_leaves_only_the_self_loop(line, per_hour, calm):
    wind = torch.full((2, 4, 3, 2), calm)

    edges = builder("hourly_hard", line, per_hour=per_hour)(batch(wind))[FARM]

    check_edges(edges)
    assert edges.self_loop.all()
    assert torch.isfinite(edges.features).all()


def test_at_the_origin_only_the_origin_hour_is_read(context):
    wind = mixed_wind(3, 8, context.nodes)
    garbage = wind.clone()
    garbage[:, :-1] = torch.randn_like(garbage[:, :-1]) * 50

    made = builder("hourly_hard", context, wind_features=True)
    first, second = made(batch(wind))[FARM], made(batch(garbage))[FARM]

    assert torch.equal(first.index, second.index)
    assert torch.equal(first.features, second.features)


def test_each_hourly_graph_is_the_origin_graph_of_its_own_hour(context):
    wind = mixed_wind(2, 5, context.nodes)
    per_hour = builder("hourly_hard", context, per_hour=True, wind_features=True)
    at_origin = builder("hourly_hard", context, wind_features=True)

    dense = per_hour(batch(wind))[FARM].to_dense()

    for hour in range(5):
        alone = at_origin(batch(wind[:, : hour + 1]))[FARM].to_dense()[:, 0]
        assert torch.equal(dense[:, hour], alone)


def test_reverse_changes_nothing_on_the_full_graph(context, gold_batch):
    forward = builder("full", context, per_region=False)(gold_batch)[FARM]
    backward = builder("full", context, per_region=False, reverse=True)(gold_batch)[
        FARM
    ]

    assert torch.equal(forward.to_dense(), backward.to_dense())
    assert forward.to_dense().all()


# --- separation from the hourly weather and from the decays ---------------------


@pytest.mark.parametrize("per_hour", [False, True])
@pytest.mark.parametrize("name", FIXED)
def test_without_wind_features_the_wind_changes_nothing(context, name, per_hour):
    made = builder(name, context, per_hour=per_hour)
    first = made(batch(mixed_wind(2, 4, context.nodes, seed=0)))[FARM]
    second = made(batch(mixed_wind(2, 4, context.nodes, seed=1)))[FARM]

    assert torch.equal(first.index, second.index)
    assert torch.equal(first.features, second.features)


@pytest.mark.parametrize("per_hour", [False, True])
@pytest.mark.parametrize(
    ("name", "decay_name"), list(itertools.product(BUILDERS, DECAYS))
)
def test_every_builder_with_every_decay(
    context, gold_batch, name, decay_name, per_hour
):
    edges = builder(name, context, per_hour=per_hour)(gold_batch)[FARM]

    weights = decay(decay_name)(edges)

    assert weights.shape == (edges.index.shape[1],)
    assert torch.isfinite(weights).all() and (weights >= 0).all()
    assert (weights <= 1).all() and (weights[edges.self_loop] == 1).all()


@pytest.mark.parametrize("sparse", ["distance_topk", "prevailing", "hourly_hard"])
def test_an_edge_has_the_same_features_in_every_builder(context, sparse):
    source = batch(mixed_wind(2, 4, context.nodes))
    options = {"per_hour": True, "wind_features": True}
    full = builder("full", context, **options)(source)[FARM]
    part = builder(sparse, context, **options)(source)[FARM]

    where = keyed(full)
    columns = torch.tensor([where[key] for key in keyed(part)])
    assert torch.equal(part.features, full.features[columns])


@pytest.mark.parametrize("name", FIXED[1:])
def test_dense_weights_of_a_fixed_graph(context, name):
    made, kernel = builder(name, context), decay("distance_kernel")
    edges = made(batch(mixed_wind(1, 1, context.nodes)))[FARM]

    weights = dense_weights(made, kernel, context)

    expected = torch.zeros(context.nodes, context.nodes)
    expected[edges.index[1], edges.index[0]] = kernel(edges)
    torch.testing.assert_close(weights, expected)


def test_dense_weights_refuses_the_hourly_graph(context):
    with pytest.raises(ValueError, match="reads the hourly wind"):
        dense_weights(builder("hourly_hard", context), None, context)


# --- one graph per region -------------------------------------------------------


def only(context: StaticContext, nodes: torch.Tensor) -> StaticContext:
    """``context`` cut down to ``nodes``, as if the others did not exist."""
    pairs = (nodes[:, None], nodes[None, :])
    return dataclasses.replace(
        context,
        node_ids=tuple(context.node_ids[i] for i in nodes.tolist()),
        region=context.region[nodes],
        distance_km=context.distance_km[pairs],
        sin_bearing=context.sin_bearing[pairs],
        cos_bearing=context.cos_bearing[pairs],
        prevailing_from_deg=context.prevailing_from_deg[nodes],
        fit_hours=context.fit_hours[nodes],
    )


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("per_hour", [False, True])
@pytest.mark.parametrize("name", BUILDERS[1:])
def test_a_regions_graph_is_the_graph_built_on_that_region_alone(
    context, name, per_hour, reverse
):
    options = {"per_hour": per_hour, "reverse": reverse}
    if name == "distance_topk":
        options["k"] = 2
    wind = mixed_wind(2, 4, context.nodes)
    whole = builder(name, context, **options)(batch(wind))[FARM].to_dense()

    assert len(context.region_names) > 1
    for code in range(len(context.region_names)):
        nodes = torch.nonzero(context.region == code).flatten()
        alone = builder(name, only(context, nodes), **options)
        expected = alone(batch(wind[:, :, nodes]))[FARM].to_dense()

        assert torch.equal(whole[..., nodes[:, None], nodes[None, :]], expected)
        outside = torch.nonzero(context.region != code).flatten()
        assert not whole[..., nodes[:, None], outside[None, :]].any()


def test_without_per_region_the_regions_are_linked(context, gold_batch):
    edges = builder("full", context, per_region=False)(gold_batch)[FARM]

    assert edges.to_dense().all()


def test_distance_topk_takes_a_k_per_region(context):
    k = {"Nordeste": 3, "Sul": 1}
    edges = builder("distance_topk", context, k=k)(
        batch(mixed_wind(1, 1, context.nodes))
    )[FARM]

    in_degree = edges.to_dense()[0, 0].sum(dim=1) - 1  # without the self-loop
    expected = torch.tensor([k[context.region_names[r]] for r in context.region])
    assert torch.equal(in_degree, expected)


def test_a_k_per_region_is_refused_for_the_pooled_graph(context):
    with pytest.raises(ValueError, match="per_region=false"):
        DistanceTopK(context, k={"Nordeste": 3, "Sul": 1}, per_region=False)


def test_a_region_without_a_k_is_refused(context):
    with pytest.raises(ValueError, match="no k for regions"):
        DistanceTopK(context, k={"Nordeste": 3})


# --- distance top-k ---------------------------------------------------------------


def test_distance_topk_links_each_node_to_its_k_nearest(context):
    k = 3
    made = DistanceTopK(context, k=k, per_region=False)
    edges = made(batch(mixed_wind(1, 1, context.nodes)))[FARM]

    mask = edges.to_dense()[0, 0] & ~torch.eye(context.nodes, dtype=torch.bool)
    assert (mask.sum(dim=1) == k).all()  # in-degree k for every destination
    for dst in range(context.nodes):
        others = context.distance_km[dst].clone()
        others[dst] = torch.inf
        farthest_kept = others[mask[dst]].max()
        assert (others[~mask[dst]] >= farthest_kept).all()


def test_equidistant_neighbours_are_taken_in_node_order():
    n, k = 152, 4
    distance = torch.full((n, n), 10.0)
    allowed = torch.ones(n, n, dtype=torch.bool)

    on = nearest(
        dataclasses.replace(line_context([-35.0] * n), distance_km=distance),
        torch.full((n,), k),
        allowed,
    )

    for dst in (0, 2, n - 1):
        expected = [src for src in range(n) if src != dst][:k]
        assert torch.nonzero(on[dst]).flatten().tolist() == expected


@pytest.mark.parametrize("chunk", [5, 7, 1000])
def test_hourly_counts_cover_every_hour_whatever_the_chunk(
    context, synthetic_view, chunk
):
    hours = np.arange(48)
    made = builder("hourly_hard", context)

    shares, incoming = hourly_counts(made, synthetic_view, hours, chunk)

    whole = made(wind_batch(synthetic_view, hours, lookback=1))[FARM]
    assert shares == pytest.approx(density(whole).numpy())
    assert float(incoming.mean()) == pytest.approx(mean_in_degree(whole))


@pytest.mark.parametrize("target", [0.0, 1.4, 2.6, 4.5, 6.9, 30.0])
def test_matched_k_gives_a_mean_in_degree_within_one(context, target):
    n = context.nodes
    k = matched_k(target, n)

    edges = DistanceTopK(context, k=k, per_region=False)(batch(mixed_wind(2, 1, n)))[
        FARM
    ]

    assert abs(mean_in_degree(edges) - min(target, n - 1)) <= 1


def test_matched_k_refuses_a_negative_target():
    with pytest.raises(ValueError):
        matched_k(-1.0, 10)


# --- cost: decisions per chunk, features per edge that is on ------------------------


class LargestTensor(TorchDispatchMode):
    """Records the largest tensor any operation outputs."""

    def __init__(self):
        super().__init__()
        self.numel = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for tensor in out if isinstance(out, (tuple, list)) else [out]:
            if isinstance(tensor, torch.Tensor):
                self.numel = max(self.numel, tensor.numel())
        return out


def test_the_hourly_graph_never_holds_a_tensor_per_pair_of_the_batch(context):
    samples, lookback, n = 4, 24, context.nodes
    graphs, chunk = samples * lookback, 8
    made = builder(
        "hourly_hard", context, per_hour=True, wind_features=True, chunk_graphs=chunk
    )
    wind = 8 * torch.randn(samples, lookback, n, 2)

    with LargestTensor() as largest:
        edges = made(batch(wind))[FARM]

    features = edges.features.numel()
    width = len(edges.feature_names)
    # The largest tensor is the features of the edges that are on, their index,
    # or one chunk's alignments: never a [B, T', N, N, F] block, and no decision
    # tensor spans more than one chunk of graphs.
    assert largest.numel <= max(chunk * n * n, features, 2 * edges.index.shape[1])
    assert largest.numel < graphs * n * n * width
    assert edges.index.shape[1] < graphs * n * n


# --- geometry from one place ------------------------------------------------------


def test_direction_geometry_comes_only_from_edges_geometry():
    forbidden = {"atan2", "arctan2", "haversine_km", "bearing_deg", "wind_to_deg"}
    folders = [Path(p.__file__).parent for p in (builders_package, decay_package)]

    for path in (f for folder in folders for f in folder.glob("*.py")):
        names = {
            node.attr if isinstance(node, ast.Attribute) else node.id
            for node in ast.walk(ast.parse(path.read_text()))
            if isinstance(node, (ast.Attribute, ast.Name))
        }
        assert not names & forbidden, (
            f"{path.name} computes geometry: {names & forbidden}"
        )
