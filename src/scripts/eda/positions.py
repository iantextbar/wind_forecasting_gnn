"""Group positions and prevailing directions (``12_positions_and_directions``).

Two static node attributes that every edge builder reads (silver ``nodes``):

1. **Position.** A group whose anomalies correlate with its neighbours much less (or
   more) than ``09``'s distance decay predicts may sit in the wrong place, or its
   output may be noisy. Per group, a weighted residual against the decay kernel over
   its near pairs, and two explanations fitted to it:

   - *attenuation* λ: noise of the group's own (independent of its neighbours) scales
     every one of its correlations by the same factor, whatever the direction;
   - *a moved position*: a grid search around the current centre. A wrong position
     lowers the correlations on one side and raises them on the other, which a
     single factor cannot mimic.

2. **Direction.** ERA5's train-mean 100 m direction (several estimators) as a stand-in
   for SIGEL's prevailing direction, and how many of D-004's fixed-direction edges
   change if it replaces SIGEL.

Train only (D-031). Matrices are ``[T, N]`` (hours × groups) with NaN where missing;
correlation and distance matrices are ``[N, N]``. Directions are degrees clockwise
from north, the direction the wind blows **from**.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import polars as pl

from scripts.eda.era5 import angle_between, direction_from
from scripts.eda.silver import pairwise_corr
from scripts.eda.spatial_decay import climatology_anomalies
from scripts.silver.build import LayerReader
from scripts.silver.config import SilverConfig
from scripts.silver.nodes import (
    GROUP,
    NODE,
    _collector_centres,
    _target_attributes,
    turbine_centres,
)
from scripts.utils.geo import EARTH_RADIUS_KM, bearing_deg, haversine_km
from scripts.utils.paths import DataPaths

logger = logging.getLogger(__name__)

KM_PER_DEGREE = np.pi * EARTH_RADIUS_KM / 180.0
# A median absolute deviation is this times the standard deviation for a normal
# sample, so dividing by it makes robust z-scores comparable to ordinary ones.
MAD_TO_SD = 1.4826
FULL_CIRCLE_DEG = 360.0
HALF_CIRCLE_DEG = 180.0

# A kernel prediction: correlation expected at each distance (km), any shape.
Predict = Callable[[np.ndarray], np.ndarray]


# --- geometry ---------------------------------------------------------------------


def _pairwise(
    expression: Callable[[pl.Expr, pl.Expr, pl.Expr, pl.Expr], pl.Expr],
    lat_a: np.ndarray,
    lon_a: np.ndarray,
    lat_b: np.ndarray,
    lon_b: np.ndarray,
) -> np.ndarray:
    """``[A, B]`` of a ``scripts.utils.geo`` expression between two point sets."""
    a_lat, b_lat = np.meshgrid(lat_a, lat_b, indexing="ij")
    a_lon, b_lon = np.meshgrid(lon_a, lon_b, indexing="ij")
    frame = pl.DataFrame(
        {
            "la": a_lat.ravel(),
            "oa": a_lon.ravel(),
            "lb": b_lat.ravel(),
            "ob": b_lon.ravel(),
        }
    )
    values = frame.select(
        expression(pl.col("la"), pl.col("oa"), pl.col("lb"), pl.col("ob"))
    ).to_series()

    return values.to_numpy().astype(np.float64).reshape(a_lat.shape)


def distances_km(
    lat_a: np.ndarray, lon_a: np.ndarray, lat_b: np.ndarray, lon_b: np.ndarray
) -> np.ndarray:
    """Great-circle distance (km) from each of ``[A]`` points to each of ``[B]``:
    ``[A, B]``."""
    return _pairwise(haversine_km, lat_a, lon_a, lat_b, lon_b)


def bearings_deg(
    lat_a: np.ndarray, lon_a: np.ndarray, lat_b: np.ndarray, lon_b: np.ndarray
) -> np.ndarray:
    """Initial bearing (degrees from north) from each of ``[A]`` points to each of
    ``[B]``: ``[A, B]``."""
    return _pairwise(bearing_deg, lat_a, lon_a, lat_b, lon_b)


def offset_grid(radius_km: float, step_km: float) -> tuple[np.ndarray, np.ndarray]:
    """East and north offsets (km), ``[C]`` each, of a square grid of spacing
    ``step_km`` clipped to a disc of ``radius_km``; (0, 0) is included."""
    steps = np.arange(-radius_km, radius_km + step_km / 2, step_km)
    east, north = np.meshgrid(steps, steps)
    inside = np.hypot(east, north) <= radius_km

    return east[inside], north[inside]


def shifted(
    lat: float, lon: float, east_km: np.ndarray, north_km: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Positions (degrees) ``east_km`` and ``north_km`` from (lat, lon).

    A local flat approximation: over the ≤ 100 km searched its error is far below
    the 2 km grid step.
    """
    new_lat = lat + north_km / KM_PER_DEGREE
    new_lon = lon + east_km / (KM_PER_DEGREE * np.cos(np.radians(lat)))
    return new_lat, new_lon


# --- residuals against the decay kernel ---------------------------------------------


@dataclass(frozen=True)
class ResidualSetup:
    """Which pairs a group's residual uses, and how they are weighted.

    ``near_km``: pairs farther apart do not count. ``weight_km``: a pair's weight is
    ``exp(−d / weight_km)``, so near pairs, where the kernel is steep and a wrong
    position shows most, dominate. ``min_pairs``: fewer near pairs, no residual.
    """

    near_km: float
    weight_km: float
    min_pairs: int


def pair_weights(d: np.ndarray, setup: ResidualSetup) -> np.ndarray:
    """Weights of pairs at distances ``d`` (km, any shape); 0 beyond ``near_km``
    and where ``d`` is NaN."""
    with np.errstate(invalid="ignore"):
        near = d <= setup.near_km
    return np.where(near, np.exp(-np.nan_to_num(d) / setup.weight_km), 0.0)


def attenuation(obs: np.ndarray, pred: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted least-squares factor λ in ``obs ≈ λ · pred`` along the last axis.

    Returns NaN where the weights sum to zero.
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        return (w * obs * pred).sum(-1) / (w * pred * pred).sum(-1)


def weighted_rmse(obs: np.ndarray, pred: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted root-mean-square of ``obs − pred`` along the last axis."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.sqrt((w * (obs - pred) ** 2).sum(-1) / w.sum(-1))


def _predict(predict: Predict, d: np.ndarray) -> np.ndarray:
    # Isotonic fits take 1-D input only; kernel functions take any shape.
    return np.asarray(predict(d.ravel()), dtype=np.float64).reshape(d.shape)


def decay_residuals(
    r: np.ndarray, d: np.ndarray, predict: Predict, setup: ResidualSetup
) -> pl.DataFrame:
    """Per group, how its correlations depart from the decay kernel.

    Args:
        r: ``[N, N]`` zero-lag correlation of anomalies (NaN: not enough overlap).
        d: ``[N, N]`` distance between group centres (km).
        predict: the kernel, expected correlation at a distance.
        setup: pairs used and their weights.

    Returns:
        Per group ``index`` (row of ``r``): ``near_pairs``, ``nearest_km``,
        ``residual`` (weighted mean of r − k(d)), ``rmse`` (weighted, λ = 1),
        ``attenuation`` (λ) and ``rmse_attenuated``; null with fewer than
        ``min_pairs`` near pairs.
    """
    off_diagonal = ~np.eye(len(r), dtype=bool)
    usable = np.isfinite(r) & off_diagonal
    w = np.where(usable, pair_weights(d, setup), 0.0)
    obs = np.nan_to_num(r)
    pred = _predict(predict, np.nan_to_num(d))

    near_pairs = (w > 0).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        residual = (w * (obs - pred)).sum(axis=1) / w.sum(axis=1)
    lam = attenuation(obs, pred, w)
    nearest = np.where(off_diagonal, d, np.inf).min(axis=1)
    enough = near_pairs >= setup.min_pairs

    def kept(x: np.ndarray) -> pl.Series:
        return pl.Series(np.where(enough, x, np.nan)).fill_nan(None)

    return pl.DataFrame(
        {
            "index": np.arange(len(r)),
            "near_pairs": near_pairs,
            "nearest_km": nearest,
            "residual": kept(residual),
            "rmse": kept(weighted_rmse(obs, pred, w)),
            "attenuation": kept(lam),
            "rmse_attenuated": kept(weighted_rmse(obs, lam[:, None] * pred, w)),
        }
    )


def robust_z(x: np.ndarray) -> np.ndarray:
    """``(x − median) / (1.4826 · MAD)``, NaN ignored; outliers do not inflate the
    scale as they would a standard deviation."""
    centre = np.nanmedian(x)
    scale = MAD_TO_SD * np.nanmedian(np.abs(x - centre))
    return (x - centre) / scale


def fit_positions(
    g: int,
    cand_lat: np.ndarray,
    cand_lon: np.ndarray,
    r: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    predict: Predict,
    setup: ResidualSetup,
) -> pl.DataFrame:
    """How well group ``g`` placed at each candidate position fits the kernel.

    Partners and their weights are fixed by the **current** position (``lat[g]``,
    ``lon[g]``), so candidates are compared on the same pairs; every other group
    keeps its position.

    Args:
        g: the group's index. cand_lat, cand_lon: ``[C]`` candidate positions.
        r: ``[N, N]`` correlations. lat, lon: ``[N]`` current centres (degrees).

    Returns:
        Per candidate (in order): ``rmse`` (λ = 1), ``attenuation`` and
        ``rmse_attenuated``, ``residual`` (weighted mean, λ = 1).
    """
    current = distances_km(lat[[g]], lon[[g]], lat, lon)[0]
    partners = np.isfinite(r[g]) & (np.arange(len(lat)) != g)
    w = np.where(partners, pair_weights(current, setup), 0.0)
    keep = w > 0
    w, obs = w[keep], r[g, keep]
    if keep.sum() < setup.min_pairs:
        nan = np.full(len(cand_lat), np.nan)
        return pl.DataFrame(
            {"rmse": nan, "attenuation": nan, "rmse_attenuated": nan, "residual": nan}
        )

    d = distances_km(cand_lat, cand_lon, lat[keep], lon[keep])
    pred = _predict(predict, d)
    lam = attenuation(obs[None, :], pred, w[None, :])

    return pl.DataFrame(
        {
            "rmse": weighted_rmse(obs[None, :], pred, w[None, :]),
            "attenuation": lam,
            "rmse_attenuated": weighted_rmse(obs[None, :], lam[:, None] * pred, w),
            "residual": (w * (obs - pred)).sum(-1) / w.sum(),
        }
    )


@dataclass(frozen=True)
class SearchSetup:
    """Grid searched around a group's centre: ``radius_km`` and ``step_km``."""

    radius_km: float
    step_km: float


def position_search(
    g: int,
    r: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    predict: Predict,
    setup: ResidualSetup,
    search: SearchSetup,
) -> dict[str, float]:
    """Best position for group ``g`` on a grid around its centre, with and without
    an attenuation factor.

    Returns ``rmse_here`` / ``rmse_here_attenuated`` (current position), and for the
    best candidate of each model its ``shift_km``, ``shift_bearing_deg`` (from the
    current centre), ``rmse`` and, for the attenuated model, ``attenuation``.
    """
    east, north = offset_grid(search.radius_km, search.step_km)
    cand_lat, cand_lon = shifted(lat[g], lon[g], east, north)
    fits = fit_positions(g, cand_lat, cand_lon, r, lat, lon, predict, setup)
    here = int(np.flatnonzero((east == 0) & (north == 0))[0])
    shift = np.hypot(east, north)
    bearing = np.degrees(np.arctan2(east, north)) % FULL_CIRCLE_DEG

    keys = (
        "rmse_here",
        "rmse_here_attenuated",
        "attenuation_here",
        "moved_shift_km",
        "moved_bearing_deg",
        "moved_rmse",
        "moved_latitude",
        "moved_longitude",
        "both_shift_km",
        "both_bearing_deg",
        "both_rmse",
        "both_attenuation",
    )
    if fits["rmse"].is_nan().all():
        return dict.fromkeys(keys, np.nan)

    best = int(np.nanargmin(fits["rmse"].to_numpy()))
    best_att = int(np.nanargmin(fits["rmse_attenuated"].to_numpy()))
    return {
        "rmse_here": fits["rmse"][here],
        "rmse_here_attenuated": fits["rmse_attenuated"][here],
        "attenuation_here": fits["attenuation"][here],
        "moved_shift_km": float(shift[best]),
        "moved_bearing_deg": float(bearing[best]),
        "moved_rmse": fits["rmse"][best],
        "moved_latitude": float(cand_lat[best]),
        "moved_longitude": float(cand_lon[best]),
        "both_shift_km": float(shift[best_att]),
        "both_bearing_deg": float(bearing[best_att]),
        "both_rmse": fits["rmse_attenuated"][best_att],
        "both_attenuation": fits["attenuation"][best_att],
    }


# --- other witnesses ----------------------------------------------------------------


def own_period_correlations(
    x: np.ndarray, month: np.ndarray, hour: np.ndarray, g: int, min_overlap: int
) -> np.ndarray:
    """``[N]`` correlation of group ``g``'s anomalies with every group's, with the
    climatology of **every** group fitted on ``g``'s own hours.

    09's anomalies remove each group's climatology over all its train hours. For a
    group with a short history, its climatology comes from one year while its
    partners' average several, so their anomalies keep that year's departure from
    normal and its own do not, which lowers their correlation for a reason that is
    not position. Fitting every climatology on the same hours removes that.

    Args:
        x: ``[T, N]`` raw values; month, hour: ``[T]`` local calendar.
        min_overlap: fewer shared hours give NaN.
    """
    rows = np.isfinite(x[:, g])
    anomalies = climatology_anomalies(x[rows], month[rows], hour[rows])
    return pairwise_corr(anomalies, min_overlap)[g]


def era5_witness(
    cf: np.ndarray, speed: np.ndarray, d: np.ndarray, near_km: float, min_overlap: int
) -> pl.DataFrame:
    """Per group: where ERA5 speed best matches its output, among group centres.

    ERA5 at the group's own centre against ERA5 at every other centre within
    ``near_km``: if output followed the wind of a point far from the stated centre
    better than its own, the centre may be wrong. Independent of the neighbours'
    output, so their noise does not enter.

    Args:
        cf, speed: ``[T, N]`` anomalies (capacity factor, ERA5 100 m speed).
        d: ``[N, N]`` distances (km).

    Returns:
        Per ``index``: ``r_era5_own``, ``r_era5_best`` (over own and near centres),
        ``best_km`` (distance from the centre to the best one; 0 if its own).
    """
    n = cf.shape[1]
    r = pairwise_corr(np.hstack([cf, speed]), min_overlap)[:n, n:]
    near = np.where(d <= near_km, r, np.nan)
    np.fill_diagonal(near, np.diag(r))
    filled = np.where(np.isfinite(near), near, -np.inf)
    best = filled.argmax(axis=1)
    has_any = np.isfinite(near).any(axis=1)

    return pl.DataFrame(
        {
            "index": np.arange(n),
            "r_era5_own": pl.Series(np.diag(r)).fill_nan(None),
            "r_era5_best": pl.Series(
                np.where(has_any, filled[np.arange(n), best], np.nan)
            ).fill_nan(None),
            "best_km": pl.Series(
                np.where(has_any, d[np.arange(n), best], np.nan)
            ).fill_nan(None),
        }
    )


# --- alternative positions ----------------------------------------------------------


def collector_positions(paths: DataPaths, config: SilverConfig) -> pl.DataFrame:
    """Per group: centre of its members' ONS collector points (degrees), weighted by
    their last capacity: silver's fallback position, computed for every group.

    Uses silver's own functions, so the position is the one silver would have
    chosen; streams the target table's study period (one aggregate per ONS node).
    """
    reader = LayerReader(paths)
    members = (
        reader.silver("node_members", [NODE, GROUP, "in_target"])
        .filter(pl.col("in_target"))
        .drop("in_target")
        .collect()
    )
    attributes = _target_attributes(reader, config, members)
    return _collector_centres(attributes).sort(GROUP)


def all_turbine_positions(paths: DataPaths) -> pl.DataFrame:
    """Per group: capacity-weighted centre of **all** its SIGEL turbines, whether
    SIGEL lists them as operating or not, with ``turbines`` and ``radius_km``.

    Silver positions a group from its operating turbines only; groups with none
    fall back to collector coordinates. Their non-operating turbines are the other
    plausible position (``OPERACAO`` is coded inconsistently, D-007).
    """
    turbines = (
        LayerReader(paths)
        .silver("turbines", [GROUP, "rated_mw", "latitude", "longitude"])
        .filter(pl.col(GROUP).is_not_null() & pl.col("rated_mw").is_not_null())
        .collect()
    )
    return turbine_centres(turbines).select(
        GROUP, "latitude", "longitude", "turbines", "radius_km"
    )


# --- directions -----------------------------------------------------------------------


def circular_mean_deg(
    degrees: np.ndarray, weights: np.ndarray | None = None, axis: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Mean direction (degrees) and resultant length (0–1) along ``axis``; NaN
    ignored. ``weights`` (same shape) default to 1."""
    rad = np.radians(degrees)
    w = np.ones_like(rad) if weights is None else weights
    w = np.where(np.isfinite(rad) & np.isfinite(w), w, 0.0)
    s = (w * np.nan_to_num(np.sin(rad))).sum(axis)
    c = (w * np.nan_to_num(np.cos(rad))).sum(axis)
    total = w.sum(axis)
    with np.errstate(invalid="ignore", divide="ignore"):
        length = np.hypot(s, c) / total
    mean = np.degrees(np.arctan2(s, c)) % FULL_CIRCLE_DEG
    return np.where(total > 0, mean, np.nan), length


def modal_sector_deg(degrees: np.ndarray, sector_deg: float) -> np.ndarray:
    """``[N]`` centre (degrees) of the most frequent sector of each column of
    ``degrees`` ``[T, N]``; sectors are centred on multiples of ``sector_deg``, as
    a 16-point compass rose; NaN ignored."""
    n_sectors = int(round(FULL_CIRCLE_DEG / sector_deg))
    out = np.full(degrees.shape[1], np.nan)
    for j in range(degrees.shape[1]):
        column = degrees[:, j]
        column = column[np.isfinite(column)]
        if column.size:
            sector = np.round(column / sector_deg).astype(int) % n_sectors
            out[j] = np.bincount(sector, minlength=n_sectors).argmax() * sector_deg
    return out


def era5_mean_directions(
    u: np.ndarray, v: np.ndarray, min_speed_ms: float, sector_deg: float
) -> pl.DataFrame:
    """Per column, ERA5's mean direction (from) over the hours given, four ways.

    - ``vector_mean_deg``: direction of the mean (u, v): the same as the circular
      mean of hourly directions weighted by speed;
    - ``unit_mean_deg``: circular mean of hourly directions, each hour equal;
    - ``energy_mean_deg``: weighted by speed³, as the energy a turbine sees;
    - ``modal_sector_deg``: most frequent ``sector_deg`` sector over hours at or
      above ``min_speed_ms`` (below it the direction says little).

    Also ``steadiness``: the resultant length of the unit vectors (1: the wind never
    turns). ``u``, ``v``: ``[T, N]`` (m/s, eastward and northward).
    """
    speed = np.hypot(u, v)
    direction = direction_from(u, v)
    vector = direction_from(np.nanmean(u, axis=0), np.nanmean(v, axis=0))
    unit, steadiness = circular_mean_deg(direction)
    energy, _ = circular_mean_deg(direction, speed**3)
    with np.errstate(invalid="ignore"):
        windy = np.where(speed >= min_speed_ms, direction, np.nan)

    return pl.DataFrame(
        {
            "vector_mean_deg": vector,
            "unit_mean_deg": unit,
            "energy_mean_deg": energy,
            "modal_sector_deg": modal_sector_deg(windy, sector_deg),
            "steadiness": steadiness,
        }
    )


def neighbour_directions(
    lat: np.ndarray,
    lon: np.ndarray,
    region: np.ndarray,
    from_deg: np.ndarray,
    k: int,
) -> pl.DataFrame:
    """Per group: circular mean of the directions of its ``k`` nearest groups of
    the same region that have one, itself excluded (leave one out), and the
    distance (km) to the farthest of them.

    ``from_deg`` ``[N]``: NaN where a group has no direction.
    """
    d = distances_km(lat, lon, lat, lon)
    usable = np.isfinite(from_deg)[None, :] & (region[:, None] == region[None, :])
    np.fill_diagonal(usable, False)
    d = np.where(usable, d, np.inf)
    order = np.argsort(d, axis=1)[:, :k]
    rows = np.arange(len(lat))[:, None]
    found = np.isfinite(d[rows, order])

    mean, _ = circular_mean_deg(
        np.where(found, from_deg[order], np.nan), found.astype(np.float64), axis=1
    )
    farthest = np.where(found, d[rows, order], np.nan)
    with np.errstate(invalid="ignore"):
        reach = np.nanmax(np.where(found.any(axis=1)[:, None], farthest, 0.0), axis=1)

    return pl.DataFrame(
        {
            f"neighbours_{k}_deg": pl.Series(mean).fill_nan(None),
            f"neighbours_{k}_km": pl.Series(
                np.where(found.all(axis=1), reach, np.nan)
            ).fill_nan(None),
        }
    )


# --- D-004 fixed-direction edges ------------------------------------------------------


@dataclass(frozen=True)
class EdgeSetup:
    """D-004's hard rule and the pairs it is compared on: ordered pairs of one
    region, ``min_km``–``max_km`` apart; i → j when the bearing i → j is within
    ``half_angle_deg`` of where i's wind blows to."""

    half_angle_deg: float
    min_km: float
    max_km: float


def edge_pairs(
    lat: np.ndarray, lon: np.ndarray, region: np.ndarray, setup: EdgeSetup
) -> pl.DataFrame:
    """Ordered pairs (``i``, ``j``) in one region within the distance band, with
    ``distance_km`` and ``bearing_deg`` (i → j)."""
    d = distances_km(lat, lon, lat, lon)
    bearing = bearings_deg(lat, lon, lat, lon)
    i, j = np.nonzero(
        (region[:, None] == region[None, :])
        & (d >= setup.min_km)
        & (d <= setup.max_km)
        & ~np.eye(len(lat), dtype=bool)
    )
    return pl.DataFrame(
        {
            "i": i,
            "j": j,
            "region": region[i],
            "distance_km": d[i, j],
            "bearing_deg": bearing[i, j],
        }
    )


def fixed_edges(
    pairs: pl.DataFrame, from_deg: np.ndarray, setup: EdgeSetup
) -> np.ndarray:
    """``[P]`` bool: D-004's edge i → j for each row of ``pairs`` given each
    source's direction ``from_deg`` ``[N]`` (NaN: the source has no rule, no edge).
    """
    wind_to = (from_deg[pairs["i"].to_numpy()] + HALF_CIRCLE_DEG) % FULL_CIRCLE_DEG
    with np.errstate(invalid="ignore"):
        return angle_between(wind_to, pairs["bearing_deg"].to_numpy()) < (
            setup.half_angle_deg
        )


def edge_agreement(
    pairs: pl.DataFrame, a: np.ndarray, b: np.ndarray, by: str = "region"
) -> pl.DataFrame:
    """How two edge sets on the same ``pairs`` agree, per ``by``.

    ``a``, ``b``: ``[P]`` bool. Columns: ``ordered_pairs``, ``edges_a``,
    ``edges_b``, ``both``, ``only_a``, ``only_b``, ``jaccard`` (both ÷ either) and
    ``differ_share`` (pairs where they differ ÷ all pairs).
    """
    frame = pairs.select(by).with_columns(pl.Series("a", a), pl.Series("b", b))
    return (
        frame.group_by(by)
        .agg(
            pl.len().alias("ordered_pairs"),
            pl.col("a").sum().alias("edges_a"),
            pl.col("b").sum().alias("edges_b"),
            (pl.col("a") & pl.col("b")).sum().alias("both"),
            (pl.col("a") & ~pl.col("b")).sum().alias("only_a"),
            (~pl.col("a") & pl.col("b")).sum().alias("only_b"),
        )
        .with_columns(
            (
                pl.col("both") / (pl.col("both") + pl.col("only_a") + pl.col("only_b"))
            ).alias("jaccard"),
            ((pl.col("only_a") + pl.col("only_b")) / pl.col("ordered_pairs")).alias(
                "differ_share"
            ),
        )
        .sort(by)
    )
