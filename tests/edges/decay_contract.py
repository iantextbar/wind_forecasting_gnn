"""The reusable check suite every edge decay passes (MODEL_PLAN §D S12, §E M3).

Use it by subclassing, in the decay's own test file::

    class TestMyDecay(DecayContract):
        def make(self) -> EdgeDecay:
            return MyDecay(...)

Nothing else is registered anywhere: a new decay (phase 7's ``wind_conditioned``
included) is a class, a YAML and one such subclass. The suite checks:

- weights in [0, 1], finite, one per edge, and exactly 1 on self-loops;
- gradients reach every parameter, and parameters stay valid under extreme
  values (finite weights and gradients, finite named values);
- on a sparse graph the weights equal the full graph's on the same edges (a decay
  sees each edge's features only, never the rest of the graph);
- it reads only the features it declares, so no wind unless it lists a wind
  feature;
- truncation-safe: a graph's weights do not change when the wind of later hours
  or the targets change;
- learned parameters are exposed by name, for logging each epoch;
- finite under bf16 autocast.
"""

from __future__ import annotations

import math

import pytest
import torch
from edges.support import batch, builder, graph_of, keyed, mixed_wind

from scripts.edges.base import FARM, EdgeDecay, Edges
from scripts.edges.builders import WIND_FEATURES
from scripts.loader.batch import Batch, StaticContext

SAMPLES, LOOKBACK = 2, 6
# Raw parameter values far outside any trained range: exp(±50) is still finite
# in float32, so a log-parametrised value must stay usable there.
EXTREME = 50.0
SPARSE = ("hourly_hard", "distance_topk", "prevailing")
# Few enough neighbours to leave pairs out on the 8-node synthetic gold.
SPARSE_OPTIONS = {"distance_topk": {"k": 3}}


class DecayContract:
    """Base of a decay's contract tests; subclasses define :meth:`make`."""

    def make(self) -> EdgeDecay:
        raise NotImplementedError

    @pytest.fixture
    def windy(self, context: StaticContext) -> Batch:
        return batch(mixed_wind(SAMPLES, LOOKBACK, context.nodes))

    def full_edges(self, context: StaticContext, windy: Batch) -> Edges:
        """Every pair, one graph per hour, with every feature attached."""
        options = {"per_hour": True, "wind_features": True}
        return builder("full", context, **options)(windy)[FARM]

    def test_range_and_self_loops(self, context, windy):
        edges = self.full_edges(context, windy)

        weights = self.make()(edges)

        assert weights.shape == (edges.index.shape[1],)
        assert torch.isfinite(weights).all()
        assert ((weights >= 0) & (weights <= 1)).all()
        assert (weights[edges.self_loop] == 1).all()

    def test_gradients_reach_every_parameter(self, context, windy):
        decay = self.make()
        edges = self.full_edges(context, windy)
        generator = torch.Generator().manual_seed(1)
        loss_weights = torch.rand(edges.index.shape[1], generator=generator)

        weights = decay(edges)
        if weights.requires_grad:
            (weights * loss_weights).sum().backward()

        for name, parameter in decay.named_parameters():
            assert parameter.grad is not None, f"no gradient reaches {name}"
            assert torch.isfinite(parameter.grad).all(), name
            assert parameter.grad.abs().sum() > 0, f"zero gradient on {name}"

    @pytest.mark.parametrize("value", [-EXTREME, EXTREME])
    def test_parameters_stay_valid_under_extreme_values(self, context, windy, value):
        decay = self.make()
        with torch.no_grad():
            for parameter in decay.parameters():
                parameter.fill_(value)
        edges = self.full_edges(context, windy)

        weights = decay(edges)
        if weights.requires_grad:
            weights.sum().backward()

        assert torch.isfinite(weights).all()
        assert ((weights >= 0) & (weights <= 1)).all()
        assert (weights[edges.self_loop] == 1).all()
        for name, parameter in decay.named_parameters():
            assert parameter.grad is None or torch.isfinite(parameter.grad).all(), name
        assert all(math.isfinite(v) for v in decay.learned_values().values())

    @pytest.mark.parametrize("sparse", SPARSE)
    def test_sparse_weights_equal_the_full_graphs_on_the_same_edges(
        self, context, windy, sparse
    ):
        decay = self.make()
        options = {"per_hour": True, "wind_features": True}
        full = builder("full", context, **options)(windy)[FARM]
        options |= SPARSE_OPTIONS.get(sparse, {})
        part = builder(sparse, context, **options)(windy)[FARM]

        on_full, on_part = decay(full), decay(part)

        where = keyed(full)
        columns = torch.tensor([where[key] for key in keyed(part)])
        assert part.index.shape[1] < full.index.shape[1]
        torch.testing.assert_close(on_part, on_full[columns], rtol=0, atol=0)

    def test_reads_only_declared_features(self, context, windy):
        decay = self.make()
        edges = self.full_edges(context, windy)
        declared = [edges.feature_names.index(f) for f in decay.required_features]
        only_declared = Edges(
            index=edges.index,
            features=edges.features[:, declared],
            feature_names=decay.required_features,
            graphs=edges.graphs,
            nodes=edges.nodes,
            steps=edges.steps,
        )

        torch.testing.assert_close(decay(only_declared), decay(edges))

    def test_no_wind_read_unless_declared(self, context, windy):
        decay = self.make()
        if set(decay.required_features) & set(WIND_FEATURES):
            pytest.skip("declares a wind feature")
        calmer = batch(mixed_wind(SAMPLES, LOOKBACK, context.nodes, seed=7))

        first = decay(self.full_edges(context, windy))
        second = decay(self.full_edges(context, calmer))

        torch.testing.assert_close(first, second, rtol=0, atol=0)

    @pytest.mark.parametrize("cut", [0, LOOKBACK // 2])
    def test_truncation_safe(self, context, windy, cut):
        decay = self.make()
        hourly = builder("hourly_hard", context, per_hour=True, wind_features=True)
        later = windy.wind.clone()
        later[:, cut + 1 :] = 3 * later[:, cut + 1 :].flip(-1) + 1
        changed = batch(later)  # also new random targets

        first, second = hourly(windy)[FARM], hourly(changed)[FARM]

        def up_to_cut(edges: Edges) -> tuple[torch.Tensor, torch.Tensor]:
            kept = (graph_of(edges) % edges.steps) <= cut
            return edges.index[:, kept], decay(edges)[kept]

        (index_a, weights_a), (index_b, weights_b) = up_to_cut(first), up_to_cut(second)
        assert torch.equal(index_a, index_b)
        torch.testing.assert_close(weights_a, weights_b, rtol=0, atol=0)

    def test_learned_parameters_are_named(self):
        decay = self.make()
        values = decay.learned_values()

        assert all(isinstance(k, str) and math.isfinite(v) for k, v in values.items())
        if any(True for _ in decay.parameters()):
            assert values, "a learned decay must expose its parameters by name"

    def test_finite_under_bf16_autocast(self, context, windy):
        edges = self.full_edges(context, windy)

        with torch.autocast("cpu", dtype=torch.bfloat16):
            weights = self.make()(edges)

        assert torch.isfinite(weights).all()
        assert ((weights >= 0) & (weights <= 1)).all()
