"""Edge builders (config group ``edges``, MODEL_PLAN §A.2): which edges exist.

``none`` lives with the contract in :mod:`scripts.edges.base`; the others are
here, one class each, and share :class:`~pairs.PairBuilder`: one on/off decision
per ordered pair, self-loops always (D-005), ``reverse`` and ``wind_features``
as options, features only on the edges that are on (:mod:`.features`).
"""

from scripts.edges.builders.distance import DistanceTopK, matched_k
from scripts.edges.builders.features import WIND_FEATURES
from scripts.edges.builders.full import FullGraph
from scripts.edges.builders.hourly import HourlyHard
from scripts.edges.builders.prevailing import PrevailingDirection

__all__ = [
    "WIND_FEATURES",
    "DistanceTopK",
    "FullGraph",
    "HourlyHard",
    "PrevailingDirection",
    "matched_k",
]
