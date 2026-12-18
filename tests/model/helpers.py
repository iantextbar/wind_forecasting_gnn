"""Helpers shared by the model-stage tests, importable as ``model.helpers``.

Plain functions rather than fixtures: they take arguments the tests vary
(origins, hours, keys), and module-scoped fixtures build sources from them.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence

import numpy as np

from scripts.loader.batch import Batch
from scripts.loader.source import GoldSource
from scripts.loader.synthetic import Transform

# Far outside every scaled channel's range, so a leak shows in any output.
GARBAGE = -7e3


def batch_at(source: GoldSource, origins: Sequence[int]) -> Batch:
    """One unshuffled batch holding exactly ``origins``, in that order."""
    return next(
        source.batches(np.array(origins), len(origins), shuffle=False, generator=None)
    )


def garbage(hours: slice, keys: Collection[str] | None = None) -> Transform:
    """A synthetic-gold transform replacing ``hours`` of every array (or of
    ``keys``): boolean arrays are flipped, the rest set to ``GARBAGE``."""

    def transform(key: str, array: np.ndarray) -> np.ndarray:
        if keys is not None and key not in keys:
            return array

        array = array.copy()
        array[hours] = ~array[hours] if array.dtype == bool else GARBAGE
        return array

    return transform
