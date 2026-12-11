"""Positions and directions EDA: residuals, position search, directions, edges."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from scripts.eda import positions as ps

SETUP = ps.ResidualSetup(near_km=500.0, weight_km=100.0, min_pairs=2)


def _kernel(d: np.ndarray) -> np.ndarray:
    return 0.2 + 0.7 * np.exp(-d / 100.0)


def _line_of_groups(n: int, spacing_km: float) -> tuple[np.ndarray, np.ndarray]:
    lon = np.arange(n) * spacing_km / ps.KM_PER_DEGREE
    return np.zeros(n), lon


def test_distances_and_bearings_match_simple_cases():
    lat, lon = np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0])

    d = ps.distances_km(lat, lon, lat, lon)
    b = ps.bearings_deg(lat, lon, lat, lon)

    assert d.shape == (3, 3) and np.allclose(np.diag(d), 0)
    assert d[0, 1] == pytest.approx(ps.KM_PER_DEGREE, rel=1e-6)
    assert b[0, 1] == pytest.approx(90.0) and b[0, 2] == pytest.approx(0.0)


def test_offset_grid_is_a_disc_containing_the_origin():
    east, north = ps.offset_grid(10.0, 5.0)

    assert ((east == 0) & (north == 0)).sum() == 1
    assert np.hypot(east, north).max() <= 10.0
    # Of the 5 × 5 grid, the 12 points beyond 10 km (corners and their
    # neighbours, at 11.2 and 14.1 km) are dropped.
    assert len(east) == 13


def test_shifted_moves_by_the_requested_km():
    lat, lon = ps.shifted(-5.0, -36.0, np.array([10.0]), np.array([-20.0]))

    d = ps.distances_km(np.array([-5.0]), np.array([-36.0]), lat, lon)[0, 0]
    assert d == pytest.approx(np.hypot(10, 20), rel=1e-3)
    assert lat[0] < -5.0 and lon[0] > -36.0


def test_pair_weights_fall_with_distance_and_stop_at_near_km():
    d = np.array([0.0, 100.0, 600.0, np.nan])

    w = ps.pair_weights(d, SETUP)

    np.testing.assert_allclose(w, [1.0, np.exp(-1.0), 0.0, 0.0])


def test_decay_residuals_recover_an_attenuated_group():
    # Group 0's correlations are all scaled by 0.5 (noise of its own); the others
    # follow the kernel exactly.
    lat, lon = _line_of_groups(5, 30.0)
    d = ps.distances_km(lat, lon, lat, lon)
    r = _kernel(d)
    r[0, :] *= 0.5
    r[:, 0] = r[0, :]
    np.fill_diagonal(r, 1.0)

    out = ps.decay_residuals(r, d, _kernel, SETUP)
    row0, row2 = out.row(0, named=True), out.row(2, named=True)

    assert row0["attenuation"] == pytest.approx(0.5)
    assert row0["rmse_attenuated"] == pytest.approx(0.0, abs=1e-12)
    assert row0["residual"] < 0 and row0["near_pairs"] == 4
    assert row0["nearest_km"] == pytest.approx(30.0, rel=1e-3)
    # A partner of the noisy group still has a negative residual, but smaller.
    assert row0["residual"] < row2["residual"] < 0


def test_decay_residuals_null_with_too_few_pairs():
    r = np.array([[1.0, np.nan], [np.nan, 1.0]])
    d = np.array([[0.0, 10.0], [10.0, 0.0]])

    out = ps.decay_residuals(r, d, _kernel, SETUP)

    assert out["residual"].null_count() == 2 and out["near_pairs"].to_list() == [0, 0]


def test_robust_z_ignores_nan_and_resists_outliers():
    x = np.array([0.0, 1.0, -1.0, 0.5, -0.5, 100.0, -100.0, np.nan])

    z = ps.robust_z(x)

    assert z[0] == pytest.approx(0.0) and z[5] > 50 and np.isnan(z[7])


def test_position_search_finds_the_true_position():
    # Correlations were generated with group 0 at the origin; its stated position
    # is 20 km east of it. The search must move it back.
    rng = np.random.default_rng(0)
    lat = rng.uniform(-1, 1, 12)
    lon = rng.uniform(-1, 1, 12)
    lat[0], lon[0] = 0.0, 0.0
    r = _kernel(ps.distances_km(lat, lon, lat, lon))
    np.fill_diagonal(r, 1.0)
    stated_lat, stated_lon = lat.copy(), lon.copy()
    moved_lat, moved_lon = ps.shifted(0.0, 0.0, np.array([20.0]), np.zeros(1))
    stated_lat[0], stated_lon[0] = moved_lat[0], moved_lon[0]

    out = ps.position_search(
        0,
        r,
        stated_lat,
        stated_lon,
        _kernel,
        ps.ResidualSetup(500.0, 100.0, 3),
        ps.SearchSetup(radius_km=40.0, step_km=2.0),
    )

    assert out["moved_shift_km"] == pytest.approx(20.0, abs=2.1)
    assert out["moved_bearing_deg"] == pytest.approx(270.0, abs=10.0)
    assert out["moved_rmse"] < 0.01 < out["rmse_here"]
    assert out["both_attenuation"] == pytest.approx(1.0, abs=0.05)


def test_position_search_without_partners_is_nan():
    r = np.full((2, 2), np.nan)
    out = ps.position_search(
        0,
        r,
        np.zeros(2),
        np.array([0.0, 0.1]),
        _kernel,
        SETUP,
        ps.SearchSetup(10.0, 5.0),
    )

    assert all(np.isnan(v) for v in out.values())


def test_own_period_correlations_fit_climatology_on_the_groups_hours():
    # Group 1 exists only in the second half. Over that half, group 0 sits 1 above
    # its full-period mean, a level shift; refitted on the shared hours it is gone
    # and the two groups' identical daily wiggles correlate perfectly.
    t = 48
    hour = np.tile(np.arange(2), t // 2)
    month = np.ones(t, dtype=int)
    wiggle = np.sin(np.arange(t) / 3.0)
    x = np.column_stack([wiggle + (np.arange(t) >= t // 2), wiggle])
    x[: t // 2, 1] = np.nan

    r = ps.own_period_correlations(x, month, hour, g=1, min_overlap=10)

    assert r[0] == pytest.approx(1.0)


def test_era5_witness_finds_the_matching_point():
    # Group 0's output follows the wind at group 1's centre, not its own.
    rng = np.random.default_rng(1)
    speed = rng.normal(size=(500, 3))
    cf = np.column_stack([speed[:, 1], speed[:, 1], speed[:, 2]])
    d = np.array([[0, 30, 300], [30, 0, 300], [300, 300, 0]], dtype=float)

    out = ps.era5_witness(cf, speed, d, near_km=100.0, min_overlap=10)
    row0, row2 = out.row(0, named=True), out.row(2, named=True)

    assert row0["r_era5_best"] == pytest.approx(1.0) and row0["best_km"] == 30
    assert row0["r_era5_own"] < 0.3
    # Group 2 has no other centre within reach: its own is the best.
    assert row2["best_km"] == 0


def test_circular_mean_handles_the_wrap_and_weights():
    mean, length = ps.circular_mean_deg(np.array([350.0, 10.0, np.nan]))
    weighted, _ = ps.circular_mean_deg(
        np.array([0.0, 90.0]), weights=np.array([1.0, 3.0])
    )

    assert mean == pytest.approx(0.0, abs=1e-9) or mean == pytest.approx(360.0)
    assert length == pytest.approx(np.cos(np.radians(10)))
    assert weighted == pytest.approx(np.degrees(np.arctan2(3, 1)))


def test_modal_sector_rounds_to_sixteen_points():
    degrees = np.array([[100.0], [115.0], [120.0], [200.0], [np.nan]])

    assert ps.modal_sector_deg(degrees, 22.5)[0] == pytest.approx(112.5)


def test_era5_mean_directions_estimators():
    # Strong easterly hours (from 90°) and weak northerly ones (from 0°), equal in
    # number: the unit mean sits halfway, speed weighting pulls toward the east.
    u = np.array([[-8.0], [-8.0], [0.0], [0.0]])
    v = np.array([[0.0], [0.0], [-2.0], [-2.0]])

    out = ps.era5_mean_directions(u, v, min_speed_ms=3.0, sector_deg=22.5).row(
        0, named=True
    )

    assert out["unit_mean_deg"] == pytest.approx(45.0)
    assert out["vector_mean_deg"] == pytest.approx(np.degrees(np.arctan2(8, 2)))
    assert 45.0 < out["vector_mean_deg"] < out["energy_mean_deg"] < 90.0
    # Only the strong hours reach 3 m/s.
    assert out["modal_sector_deg"] == pytest.approx(90.0)
    assert out["steadiness"] == pytest.approx(np.sqrt(2) / 2)


def test_neighbour_directions_leave_the_group_out_and_stay_in_region():
    lat = np.zeros(4)
    lon = np.array([0.0, 0.1, 0.2, 0.15])
    region = np.array(["N", "N", "N", "S"])
    from_deg = np.array([np.nan, 80.0, 100.0, 270.0])

    out = ps.neighbour_directions(lat, lon, region, from_deg, k=2)

    assert out["neighbours_2_deg"][0] == pytest.approx(90.0)
    # Group 1's only same-region neighbour with a direction is group 2.
    assert out["neighbours_2_deg"][1] == pytest.approx(100.0)
    assert out["neighbours_2_km"][1] is None
    assert out["neighbours_2_deg"][3] is None


def test_fixed_edges_follow_where_the_wind_blows_to():
    setup = ps.EdgeSetup(half_angle_deg=45.0, min_km=20.0, max_km=300.0)
    # Group 1 lies ~111 km west of 0, group 2 ~222 km north of 0 (so 1 is 64° off
    # its downwind direction); group 3, in another region, is never paired.
    lat = np.array([0.0, 0.0, 2.0, 0.0])
    lon = np.array([0.0, -1.0, 0.0, 0.5])
    region = np.array(["N", "N", "N", "S"])
    pairs = ps.edge_pairs(lat, lon, region, setup)
    from_east = np.array([90.0, 90.0, 90.0, 90.0])

    edges = ps.fixed_edges(pairs, from_east, setup)
    on = {(i, j) for i, j, e in zip(pairs["i"], pairs["j"], edges, strict=True) if e}

    assert set(pairs["region"]) == {"N"}
    assert (0, 1) in on and (2, 1) not in on and (0, 2) not in on
    # Without a direction, a source has no edge.
    no_direction = np.array([np.nan, 90.0, 90.0, 90.0])
    assert not ps.fixed_edges(pairs, no_direction, setup)[pairs["i"] == 0].any()


def test_edge_agreement_counts():
    pairs = pl.DataFrame({"region": ["N", "N", "N", "S"]})
    a = np.array([True, True, False, False])
    b = np.array([True, False, True, False])

    out = ps.edge_agreement(pairs, a, b).row(0, named=True)

    assert (out["both"], out["only_a"], out["only_b"]) == (1, 1, 1)
    assert out["jaccard"] == pytest.approx(1 / 3)
    assert out["differ_share"] == pytest.approx(2 / 3)
