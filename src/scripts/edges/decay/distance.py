"""Distance decays (config group ``edges/decay``, D-035): w = exp(−(d/ℓ)^p).

``distance_kernel`` fixes ℓ and p = 2, DCRNN's Gaussian kernel (ladder step 2);
``learned_distance`` learns both (step 3). The kernel weighs edges that exist and
adds none, so it keeps the builder's sparsity (MODEL_PLAN §A.1). DCRNN also
zeroes weights below a threshold; here the edge builder decides which edges
exist, so the decay never cuts.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from scripts.edges.base import EdgeDecay, Edges

DISTANCE = "distance_km"
GAUSSIAN_POWER = 2.0
# (d/ℓ)^p is capped at e^5 ≈ 148, where w = exp(−148) ≈ 3e−65 is already 0 in
# float32: past it the weight cannot change, and the cap keeps exp(·) finite, so
# extreme ℓ or p give a weight of 0 with a zero gradient instead of inf · 0 = NaN.
_MAX_LOG_POWER = 5.0


def stretched_exponential(
    distance_km: Tensor, log_ell_km: Tensor, log_p: Tensor
) -> Tensor:
    """``[E]`` w = exp(−(d/ℓ)^p) in [0, 1], exactly 1 at d = 0.

    Computed in log space, (d/ℓ)^p = exp(p · (log d − log ℓ)), so ℓ = exp(log ℓ)
    and p = exp(log p) are positive by construction and never overflow, and the
    gradient stays finite for any finite parameters. At d = 0 (a self-loop, or two
    nodes at one position) log d is −∞: those edges take w = 1 through a second
    ``where``, so no −∞ · 0 reaches the gradient.

    Args:
        distance_km: ``[E]`` edge length d (km), ≥ 0.
        log_ell_km: scalar log ℓ, ℓ in km.
        log_p: scalar log p.
    """
    positive = distance_km > 0
    safe = torch.where(positive, distance_km, torch.ones_like(distance_km))

    log_power = torch.exp(log_p) * (torch.log(safe) - log_ell_km)
    weight = torch.exp(-torch.exp(log_power.clamp(max=_MAX_LOG_POWER)))

    return torch.where(positive, weight, torch.ones_like(weight))


class DistanceKernel(EdgeDecay):
    """``edges/decay=distance_kernel``: fixed Gaussian w = exp(−(d/σ)²).

    Args:
        sigma_km: kernel width σ (km).
    """

    required_features = (DISTANCE,)

    def __init__(self, *, sigma_km: float) -> None:
        super().__init__()
        if not sigma_km > 0:
            raise ValueError(f"sigma_km must be positive, not {sigma_km}")
        self.sigma_km = sigma_km
        # Buffers: fixed, but they follow the module to its device.
        self.register_buffer("log_ell_km", torch.tensor(math.log(sigma_km)))
        self.register_buffer("log_p", torch.tensor(math.log(GAUSSIAN_POWER)))

    def weigh(self, edges: Edges) -> Tensor:
        distance = edges.feature(DISTANCE).float()

        return stretched_exponential(distance, self.log_ell_km, self.log_p)


class LearnedDistance(EdgeDecay):
    """``edges/decay=learned_distance``: w = exp(−(d/ℓ)^p) with ℓ and p learned
    (D-035). Started at the fixed kernel (``ell_km`` = σ, ``p`` = 2), step 3 then
    differs from step 2 only by learning them.

    Parameters are ``log_ell_km`` and ``log_p``: the logs keep ℓ, p > 0, and make
    a step of the optimiser a relative change, whatever ℓ's scale in km.

    Args:
        ell_km: initial ℓ (km).
        p: initial p.
    """

    required_features = (DISTANCE,)

    def __init__(self, *, ell_km: float, p: float) -> None:
        super().__init__()
        if not (ell_km > 0 and p > 0):
            raise ValueError(f"ell_km and p must be positive, not {ell_km}, {p}")
        self.log_ell_km = nn.Parameter(torch.tensor(math.log(ell_km)))
        self.log_p = nn.Parameter(torch.tensor(math.log(p)))

    def weigh(self, edges: Edges) -> Tensor:
        distance = edges.feature(DISTANCE).float()

        return stretched_exponential(distance, self.log_ell_km, self.log_p)

    def learned_values(self) -> dict[str, float]:
        return {
            "ell_km": float(torch.exp(self.log_ell_km.detach())),
            "p": float(torch.exp(self.log_p.detach())),
        }
