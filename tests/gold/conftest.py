"""Fixtures for the gold tests; synthetic inputs are in ``gold_synthetic``."""

from __future__ import annotations

import pytest
from gold_synthetic import silver_reader, write_silver
from silver_synthetic import CONFIG

from scripts.gold.build import write_gold
from scripts.gold.store import GoldStore
from scripts.utils.paths import DataPaths


@pytest.fixture(scope="session")
def reader():
    return silver_reader()


@pytest.fixture(scope="session")
def store(reader, tmp_path_factory) -> GoldStore:
    root = tmp_path_factory.mktemp("gold")
    write_gold(root, reader, CONFIG)

    return GoldStore.open(root)


@pytest.fixture
def paths(reader, tmp_path) -> DataPaths:
    """A data root holding the synthetic silver."""
    paths = DataPaths(tmp_path)
    write_silver(paths, reader)

    return paths
