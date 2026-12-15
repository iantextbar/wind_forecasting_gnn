"""A toy wind-dependent decay, defined only here, through the decay contract.

It stands in for phase 7's ``wind_conditioned`` decay: adding it touches no file
but this one, which proves a new decay plugs in as a class (plus a YAML) and
passes the same checks as the M3 decays (MODEL_PLAN §D S12).
"""

from __future__ import annotations

import math

import pytest
import torch
from edges.decay_contract import DecayContract
from edges.support import BUILDERS, batch, builder, mixed_wind

from scripts.edges.base import FARM, EdgeDecay, Edges, dense_weights
from scripts.edges.builders.pairs import check_pairing


class ToyWindDecay(EdgeDecay):
    """w = σ(a · alignment + b · speed) · exp(−d / ℓ): fades slower along the
    wind. ``a``, ``b`` and log ℓ are learned."""

    required_features = ("distance_km", "alignment", "speed_ms")

    def __init__(self, ell_km: float = 300.0) -> None:
        super().__init__()
        self.a = torch.nn.Parameter(torch.tensor(1.0))
        self.b = torch.nn.Parameter(torch.tensor(0.1))
        self.log_ell_km = torch.nn.Parameter(torch.tensor(math.log(ell_km)))

    def weigh(self, edges: Edges) -> torch.Tensor:
        gate = torch.sigmoid(
            self.a * edges.feature("alignment") + self.b * edges.feature("speed_ms")
        )
        # d · exp(−log ℓ), not d / exp(log ℓ): at a tiny ℓ the division's
        # gradient is 0 · ∞ = NaN, which the contract's extreme-value check
        # catches.
        inverse_ell = torch.exp(-self.log_ell_km)
        return gate * torch.exp(-edges.feature("distance_km") * inverse_ell)

    def learned_values(self) -> dict[str, float]:
        return {
            "a": float(self.a),
            "b": float(self.b),
            "ell_km": float(self.log_ell_km.exp()),
        }


class TestToyWindDecay(DecayContract):
    def make(self):
        return ToyWindDecay()


@pytest.mark.parametrize("name", BUILDERS[1:])
def test_it_refuses_a_builder_without_wind_features(context, name):
    without = builder(name, context, wind_features=False)
    edges = without(batch(mixed_wind(2, 3, context.nodes)))[FARM]

    with pytest.raises(ValueError, match="needs edge features"):
        ToyWindDecay()(edges)
    with pytest.raises(ValueError, match="needs edge features"):
        check_pairing(without, ToyWindDecay())


@pytest.mark.parametrize("name", BUILDERS[1:])
def test_it_works_with_every_builder_that_attaches_wind(context, name):
    with_wind = builder(name, context, wind_features=True)
    check_pairing(with_wind, ToyWindDecay())

    weights = ToyWindDecay()(with_wind(batch(mixed_wind(2, 3, context.nodes)))[FARM])

    assert torch.isfinite(weights).all()


def test_the_wind_changes_its_weights(context):
    full = builder("full", context, wind_features=True)
    decay = ToyWindDecay()

    first = decay(full(batch(mixed_wind(2, 3, context.nodes, seed=0)))[FARM])
    second = decay(full(batch(mixed_wind(2, 3, context.nodes, seed=1)))[FARM])

    assert not torch.equal(first, second)


def test_a_fixed_graph_consumer_refuses_wind_features(context):
    with pytest.raises(ValueError, match="reads the hourly wind"):
        dense_weights(
            builder("full", context, wind_features=True), ToyWindDecay(), context
        )
