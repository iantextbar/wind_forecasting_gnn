"""Which way an edge points: the source's wind, in gold's ``[dst, src]`` layout."""

import numpy as np
import polars as pl
import pytest

from scripts.edges.geometry import alignment, wind_from_direction
from scripts.gold.static import geometry

WEST, EAST = 0, 1  # two nodes on one parallel


@pytest.fixture
def bearing_parts() -> tuple[np.ndarray, np.ndarray]:
    nodes = pl.DataFrame({"latitude": [-5.0, -5.0], "longitude": [-36.0, -35.0]})
    bearing = np.radians(geometry(nodes)["bearing_deg"].astype(np.float64))

    return np.sin(bearing), np.cos(bearing)


def test_the_sources_wind_decides_whether_it_points_at_the_destination(bearing_parts):
    # Blowing east at the western node, north at the eastern one.
    u, v = np.array([5.0, 0.0]), np.array([0.0, 5.0])

    found = alignment(u, v, *bearing_parts)

    # West → east follows the west node's wind; east → west goes across the east's.
    assert found[EAST, WEST] == pytest.approx(1, abs=1e-3)
    assert found[WEST, EAST] == pytest.approx(0, abs=1e-2)
    assert np.isnan(np.diag(found)).all()


def test_the_destinations_wind_plays_no_part(bearing_parts):
    calm_to_the_north = np.array([5.0, 0.0]), np.array([0.0, 0.0])
    gale_to_the_west = np.array([5.0, -20.0]), np.array([0.0, 0.0])

    with np.errstate(invalid="ignore"):  # a calm source has no direction
        first = alignment(*calm_to_the_north, *bearing_parts)
        second = alignment(*gale_to_the_west, *bearing_parts)

    assert first[EAST, WEST] == second[EAST, WEST]
    assert np.isnan(first[WEST, EAST])  # calm source


def test_leading_axes_are_kept(bearing_parts):
    u = np.ones((4, 3, 2))  # batch, time, source

    assert alignment(u, u, *bearing_parts).shape == (4, 3, 2, 2)


@pytest.mark.parametrize(
    ("from_deg", "towards"),
    [(270.0, (1.0, 0.0)), (0.0, (0.0, -1.0)), (90.0, (-1.0, 0.0))],
)
def test_a_direction_names_where_the_wind_comes_from(from_deg, towards):
    u, v = wind_from_direction(np.array(from_deg))

    assert (u, v) == pytest.approx(towards, abs=1e-12)
