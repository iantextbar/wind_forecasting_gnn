"""Node order and pairwise geometry, with the edge direction [dst, src]."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import polars as pl
import pytest

from scripts.eda.silver import group_pairs
from scripts.gold.static import GEOMETRY, NODE_COLUMNS, geometry, node_table


class NodesReader:
    def __init__(self, frame: pl.DataFrame) -> None:
        self.frame = frame

    def silver(self, table: str, columns: Sequence[str]) -> pl.LazyFrame:
        assert table == "nodes"
        return self.frame.lazy().select(columns)

    def bronze(self, source: str, columns: Sequence[str]) -> pl.LazyFrame:
        raise AssertionError("gold reads silver only")


def silver_nodes(rows: list[tuple]) -> pl.DataFrame:
    """Rows of (group, latitude, longitude, usable)."""
    return pl.DataFrame(
        rows, schema=["stable_group", "latitude", "longitude", "usable"], orient="row"
    ).with_columns(
        region=pl.lit("Nordeste"),
        state=pl.lit("RN"),
        position_source=pl.lit("sigel_turbines"),
        prevailing_from_deg=pl.lit(None, pl.Float64),
    )


ROWS = [
    ("east", -5.0, -36.0, True),
    ("dropped", -5.0, -36.5, False),
    ("west", -5.0, -37.0, True),
    ("south", -9.0, -36.5, True),
]


def test_node_table_keeps_usable_groups_in_group_order():
    nodes = node_table(NodesReader(silver_nodes(ROWS)))

    assert nodes["stable_group"].to_list() == ["east", "south", "west"]
    assert tuple(nodes.columns) == NODE_COLUMNS
    assert nodes["prevailing_from_deg"].null_count() == 3


def test_node_table_refuses_a_group_without_position():
    rows = [*ROWS, ("nowhere", None, None, True)]

    with pytest.raises(ValueError, match="nowhere"):
        node_table(NodesReader(silver_nodes(rows)))


def test_node_table_refuses_groups_sharing_a_position():
    # Two groups placed on one ONS collector (the fallback position).
    rows = [*ROWS, ("twin", -5.0, -37.0, True)]

    with pytest.raises(ValueError, match="sharing a position.*twin"):
        node_table(NodesReader(silver_nodes(rows)))


def test_bearing_is_nan_wherever_positions_coincide():
    # geometry alone, bypassing node_table's refusal.
    nodes = pl.DataFrame({"latitude": [-5.0, -5.0, -9.0], "longitude": [-36.0] * 3})
    arrays = geometry(nodes)
    same = np.array([[1, 1, 0], [1, 1, 0], [0, 0, 1]], dtype=bool)

    np.testing.assert_array_equal(np.isnan(arrays["bearing_deg"]), same)
    np.testing.assert_array_equal(arrays["distance_km"][same], 0)
    assert (arrays["distance_km"][~same] > 0).all()


def test_bearing_points_from_source_to_destination():
    nodes = node_table(NodesReader(silver_nodes(ROWS)))
    east, south, west = range(3)
    bearing = geometry(nodes)["bearing_deg"]

    # [dst, src]: from a source due east, the flow to the destination heads west.
    assert bearing[west, east] == pytest.approx(270, abs=0.5)
    assert bearing[east, west] == pytest.approx(90, abs=0.5)
    assert 0 < bearing[west, south] < 90 or 270 < bearing[west, south] < 360


def test_geometry_matches_the_eda_distances():
    nodes = node_table(NodesReader(silver_nodes(ROWS)))
    arrays = geometry(nodes)
    distance, bearing = arrays["distance_km"], arrays["bearing_deg"]

    assert set(arrays) == set(GEOMETRY)
    assert all(a.dtype == np.float32 and a.shape == (3, 3) for a in arrays.values())
    np.testing.assert_array_equal(distance, distance.T)
    np.testing.assert_array_equal(np.diag(distance), 0)
    np.testing.assert_array_equal(np.isnan(bearing), np.eye(3, dtype=bool))

    index = {g: k for k, g in enumerate(nodes["stable_group"])}
    for row in group_pairs(nodes).iter_rows(named=True):
        found = distance[index[row["group_a"]], index[row["group_b"]]]
        assert found == pytest.approx(row["distance_km"], rel=1e-6)
