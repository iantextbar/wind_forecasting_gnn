"""Fixtures for the silver tests; synthetic inputs are in ``silver_synthetic``."""

from __future__ import annotations

import pytest
from silver_synthetic import HOURS


@pytest.fixture
def flat() -> list[float]:
    """Output that changes every hour (MW), so no D-032 rule fires on it."""
    return [50.0 + h for h in range(HOURS)]
