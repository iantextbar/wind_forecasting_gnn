"""Edge decays (config group ``edges/decay``, MODEL_PLAN §A.2): how much each
edge counts, a weight w ∈ [0, 1] per edge from that edge's features, 1 on
self-loops. ``none`` lives with the contract in :mod:`scripts.edges.base`.

Phase 7's ``wind_conditioned`` decay plugs in as one more class and YAML: it lists
the wind features it reads in ``required_features`` and passes
``tests/edges/decay_contract.py``.
"""

from scripts.edges.decay.distance import (
    DistanceKernel,
    LearnedDistance,
    stretched_exponential,
)

__all__ = ["DistanceKernel", "LearnedDistance", "stretched_exponential"]
