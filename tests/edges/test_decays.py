"""The M3 decays: the contract, their formulas, and their learned parameters."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from edges.decay_contract import EXTREME, DecayContract
from edges.support import DECAYS, decay, yaml_node

from scripts.conf import check_target
from scripts.conf.schema import INJECTED
from scripts.edges.base import Edges, NoDecay
from scripts.edges.decay import DistanceKernel, LearnedDistance, stretched_exponential


class TestNoDecay(DecayContract):
    def make(self):
        return NoDecay()


class TestDistanceKernel(DecayContract):
    def make(self):
        return decay("distance_kernel")


class TestLearnedDistance(DecayContract):
    def make(self):
        return decay("learned_distance")


def edges_at(distance_km: list[float], self_loop: list[bool] | None = None) -> Edges:
    """One graph of E edges with the given lengths; self-loops where asked."""
    e = len(distance_km)
    loops = self_loop or [False] * e
    src = torch.arange(e)
    dst = torch.where(torch.tensor(loops), src, (src + 1) % (e + 1))
    return Edges(
        index=torch.stack([src, dst]),
        features=torch.tensor(distance_km)[:, None],
        feature_names=("distance_km",),
        graphs=1,
        nodes=e + 1,
    )


@pytest.mark.parametrize("name", DECAYS)
def test_yaml_matches_the_decays_signature(name):
    check_target(yaml_node("edges/decay", name), "decay", INJECTED["decay"])


def test_kernel_is_dcrnns_gaussian():
    d = [0.0, 50.0, 394.5, 1000.0, 2500.0]
    sigma = 394.5

    weights = DistanceKernel(sigma_km=sigma).weigh(edges_at(d))

    expected = np.exp(-((np.array(d) / sigma) ** 2))
    np.testing.assert_allclose(weights.numpy(), expected, rtol=1e-5, atol=1e-30)


@pytest.mark.parametrize("decay_class", [DistanceKernel, LearnedDistance])
def test_weight_is_one_at_zero_distance_and_on_self_loops(decay_class):
    made = (
        decay_class(sigma_km=100.0)
        if decay_class is DistanceKernel
        else decay_class(ell_km=100.0, p=0.1)  # small p: (d/ℓ)^p is near 1 early
    )
    edges = edges_at([0.0, 0.0, 30.0], self_loop=[True, False, True])

    weights = made(edges)

    assert weights.tolist()[:2] == [1.0, 1.0]
    assert weights[2] == 1.0  # a self-loop, whatever its length


def test_learned_distance_matches_its_formula_and_starts_at_the_kernel():
    learned = decay("learned_distance")
    fixed = decay("distance_kernel")
    edges = edges_at([10.0, 200.0, 800.0])

    torch.testing.assert_close(learned(edges), fixed(edges))

    with torch.no_grad():
        learned.log_ell_km.fill_(math.log(150.0))
        learned.log_p.fill_(math.log(1.3))
    expected = np.exp(-((np.array([10.0, 200.0, 800.0]) / 150.0) ** 1.3))
    np.testing.assert_allclose(learned(edges).detach().numpy(), expected, rtol=1e-5)


def test_gradients_reach_ell_and_p_and_both_stay_positive():
    learned = LearnedDistance(ell_km=300.0, p=2.0)
    edges = edges_at([0.0, 50.0, 300.0, 900.0])

    learned(edges).sum().backward()

    assert learned.log_ell_km.grad > 0  # a longer ℓ raises every weight
    assert learned.log_p.grad != 0
    for value in (-EXTREME, EXTREME):
        with torch.no_grad():
            learned.log_ell_km.fill_(value)
            learned.log_p.fill_(value)
        values = learned.learned_values()
        assert set(values) == {"ell_km", "p"}
        assert values["ell_km"] > 0 and values["p"] > 0


def test_learned_values_are_physical():
    # It starts at the fixed kernel, so ladder step 3 differs from step 2 only by
    # learning ℓ and p.
    assert decay("learned_distance").learned_values() == pytest.approx(
        {"ell_km": decay("distance_kernel").sigma_km, "p": 2.0}
    )
    assert DistanceKernel(sigma_km=10.0).learned_values() == {}
    assert not list(DistanceKernel(sigma_km=10.0).parameters())


def test_learned_parameters_are_saved_with_the_module():
    learned = decay("learned_distance")

    assert set(learned.state_dict()) == {"log_ell_km", "log_p"}


def test_zero_distance_carries_no_nan_gradient():
    log_ell = torch.tensor(math.log(100.0), requires_grad=True)
    log_p = torch.tensor(math.log(2.0), requires_grad=True)

    stretched_exponential(torch.tensor([0.0, 5.0]), log_ell, log_p).sum().backward()

    assert torch.isfinite(log_ell.grad) and torch.isfinite(log_p.grad)


@pytest.mark.parametrize(
    "options", [{"sigma_km": 0.0}, {"sigma_km": -1.0}], ids=["zero", "negative"]
)
def test_kernel_refuses_a_width_that_is_not_positive(options):
    with pytest.raises(ValueError, match="positive"):
        DistanceKernel(**options)
