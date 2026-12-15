"""Fixtures of the edge tests, on synthetic gold."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.edges.builders.measure import wind_batch
from scripts.loader.batch import Batch, StaticContext
from scripts.loader.stats import fit_stats

LOOKBACK = 12
SAMPLES = 3


@pytest.fixture(scope="session")
def context(synthetic_view, tune_ranges, stats_config) -> StaticContext:
    stats = fit_stats(synthetic_view, tune_ranges.fit, stats_config)
    return StaticContext.build(synthetic_view, stats)


@pytest.fixture(scope="session")
def gold_batch(synthetic_view, tune_ranges) -> Batch:
    """``SAMPLES`` origins in the fit range with the synthetic ERA5 wind."""
    fit = tune_ranges.fit
    origins = np.linspace(fit.start + LOOKBACK, fit.stop - 1, SAMPLES).astype(int)
    return wind_batch(synthetic_view, origins, LOOKBACK)
