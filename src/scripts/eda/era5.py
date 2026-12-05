"""ERA5 at the wind-farm nodes: grid cells, interpolation, and wind comparisons.

ERA5 times are UTC. ``u`` is eastward and ``v`` northward wind (m/s); directions
are meteorological (where the wind blows *from*, degrees clockwise from north).
Matrices are ``[T, N]`` (hours × nodes).
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

import numpy as np
import polars as pl

from scripts.bronze.readers import Era5Grid
from scripts.eda.bronze import part_metadata
from scripts.utils.paths import DataPaths

TIME = "valid_time"
CELL_KEYS = ["latitude", "longitude"]


def node_cells(nodes: pl.DataFrame, node: str, grid: Era5Grid) -> pl.DataFrame:
    """The 4 grid cells around each node inside ``grid``, with their weights.

    Args:
        nodes: ``node``, ``latitude``, ``longitude`` (degrees).

    Returns:
        4 rows per node inside the grid (none for nodes outside): ``node``, cell
        ``latitude`` and ``longitude``, ``bilinear`` weight (sums to 1 per node)
        and ``nearest`` weight (1 on the closest cell, 0 elsewhere).
    """
    rows = []
    n_lat, n_lon = len(grid.latitudes), len(grid.longitudes)
    for name, lat, lon in nodes.select(node, *CELL_KEYS).iter_rows():
        if not (grid.south <= lat <= grid.north and grid.west <= lon <= grid.east):
            continue

        # Fractional position, in cells, from the north-west corner.
        y, x = (grid.north - lat) / grid.step, (lon - grid.west) / grid.step
        i, j = min(int(y), n_lat - 2), min(int(x), n_lon - 2)
        fy, fx = y - i, x - j
        near = (i + int(fy > 0.5), j + int(fx > 0.5))
        for di, wy in ((0, 1 - fy), (1, fy)):
            for dj, wx in ((0, 1 - fx), (1, fx)):
                rows.append(
                    {
                        node: name,
                        "latitude": float(grid.latitudes[i + di]),
                        "longitude": float(grid.longitudes[j + dj]),
                        "bilinear": wy * wx,
                        "nearest": float((i + di, j + dj) == near),
                    }
                )

    return pl.DataFrame(rows)


def weight_matrix(
    weights: pl.DataFrame, node: str, nodes: Sequence[str], kind: str
) -> tuple[pl.DataFrame, np.ndarray]:
    """Distinct cells (sorted) and the ``[C, N]`` matrix of ``kind`` weights.

    Every name in ``nodes`` must have cells in ``weights``.
    """
    cells = weights.select(CELL_KEYS).unique().sort(CELL_KEYS)
    column = {name: k for k, name in enumerate(nodes)}
    if missing := set(nodes) - set(weights[node]):
        raise ValueError(f"nodes without cells: {sorted(missing)}")

    matrix = np.zeros((cells.height, len(nodes)))
    indexed = weights.join(cells.with_row_index("cell"), on=CELL_KEYS)
    for name, cell, value in indexed.select(node, "cell", kind).iter_rows():
        if name in column:
            matrix[cell, column[name]] += value

    return cells, matrix


def cell_series(
    paths: DataPaths,
    source: str,
    cells: pl.DataFrame,
    variables: Sequence[str],
    start: datetime,
    end: datetime,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Variables of the given cells for UTC times in ``[start, end)``.

    Read part by part (one month each), so memory holds only the selected cells.

    Returns:
        ``times`` ``[T]`` (``datetime64[ms]``, UTC) and ``{variable: [T, C]}`` in
        the order of ``cells``. Raises if a cell is missing at some time.
    """
    ordered = cells.select(CELL_KEYS).with_row_index("cell")
    parts = part_metadata(paths, source)
    parts = parts.filter((pl.col("time_start") < end) & (pl.col("time_end") >= start))
    times, values = [], {name: [] for name in variables}

    for part in parts["part"]:
        frame = (
            pl.scan_parquet(paths.bronze / source / part)
            .select(TIME, *CELL_KEYS, *variables)
            .with_columns(pl.col(TIME).dt.replace_time_zone(None))
            .filter(pl.col(TIME).is_between(start, end, closed="left"))
            .join(ordered.lazy(), on=CELL_KEYS)
            .sort(TIME, "cell")
            .collect(engine="streaming")
        )
        month = frame[TIME].unique(maintain_order=True)
        if frame.height != len(month) * cells.height:
            raise ValueError(f"{source}/{part}: some cells are missing")

        times.append(month.to_numpy())
        for name in variables:
            column = frame[name].to_numpy().reshape(len(month), cells.height)
            values[name].append(column)

    return np.concatenate(times), {k: np.concatenate(v) for k, v in values.items()}


def speed(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Wind speed (m/s)."""
    return np.hypot(u, v)


def direction_from(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Direction the wind blows from, degrees in [0, 360)."""
    return np.degrees(np.arctan2(-u, -v)) % 360


def angle_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest absolute difference between directions, degrees in [0, 180]."""
    difference = np.abs(a - b) % 360
    return np.minimum(difference, 360 - difference)


def agreement(reference: np.ndarray, estimate: np.ndarray) -> pl.DataFrame:
    """Per column: pairs, correlation, bias (estimate − reference) and RMSE.

    ``[T, N]`` arrays with NaN where missing; only hours with both values count.
    """
    rows = []
    for column in range(reference.shape[1]):
        r, e = reference[:, column], estimate[:, column]
        both = ~np.isnan(r) & ~np.isnan(e)
        r, e = r[both], e[both]
        enough = both.sum() > 1
        rows.append(
            {
                "column": column,
                "pairs": int(both.sum()),
                "corr": float(np.corrcoef(r, e)[0, 1]) if enough else None,
                "bias": float((e - r).mean()) if enough else None,
                "rmse": float(np.sqrt(((e - r) ** 2).mean())) if enough else None,
            }
        )

    return pl.DataFrame(rows)


def masked_corr(x: np.ndarray, y: np.ndarray, where: np.ndarray, min_count: int):
    """Pearson correlation of two 1-D series over hours in ``where`` with both values.

    Returns ``(correlation or NaN, hours used)``.
    """
    use = where & ~np.isnan(x) & ~np.isnan(y)
    count = int(use.sum())
    if count < min_count:
        return np.nan, count
    return float(np.corrcoef(x[use], y[use])[0, 1]), count


def without_daily_cycle(x: np.ndarray, month: np.ndarray, hour: np.ndarray):
    """``x [T, N]`` minus each column's mean for the same month and hour of day.

    The matrix form of ``stations.without_daily_cycle``: long tables of every
    node and half-hour don't fit in memory. NaN stays NaN.
    """
    out = np.full_like(x, np.nan)
    keys = month * 24 + hour
    for key in np.unique(keys):
        rows = keys == key
        block = x[rows]
        valid = ~np.isnan(block)
        count = valid.sum(axis=0)
        total = np.where(valid, block, 0.0).sum(axis=0)
        mean = np.divide(
            total, count, out=np.full(total.shape, np.nan), where=count > 0
        )
        out[rows] = block - mean

    return out


def offset_correlation(
    hourly: np.ndarray,
    half_hourly: np.ndarray,
    offset: int,
    hours: np.ndarray | None = None,
) -> tuple[float, int]:
    """Pooled correlation of ``hourly[t]`` with the half-hour ``offset`` steps later.

    Args:
        hourly: ``[T, N]`` values at whole hours.
        half_hourly: ``[2T, N]``; row ``2t`` is the half-hour starting at hour t.
        offset: in half-hours; −1 is the half-hour ending at hour t.
        hours: boolean ``[T]`` selecting the hours used (default all).

    Returns:
        ``(correlation, pairs)`` over node-hours where both values exist.
    """
    t = np.arange(len(hourly)) if hours is None else np.flatnonzero(hours)
    rows = 2 * t + offset
    inside = (rows >= 0) & (rows < len(half_hourly))
    x, y = hourly[t[inside]], half_hourly[rows[inside]]
    both = ~np.isnan(x) & ~np.isnan(y)

    return float(np.corrcoef(x[both], y[both])[0, 1]), int(both.sum())


def downwind_edges(
    wind_from_deg: np.ndarray, bearings_deg: np.ndarray, half_angle_deg: float
) -> np.ndarray:
    """Whether the wind at a node blows towards each target, at each hour.

    The hard edge rule of D-004: i → j when the bearing from i to j is within
    ``half_angle_deg`` of where i's wind blows **to**.

    Args:
        wind_from_deg: ``[T]`` direction at node i (from, degrees); NaN: no edge.
        bearings_deg: ``[K]`` bearings from i to its targets (degrees).
        half_angle_deg: half-width of the downwind sector.

    Returns:
        ``[T, K]`` boolean.
    """
    wind_to = (wind_from_deg + 180) % 360

    with np.errstate(invalid="ignore"):
        return angle_between(wind_to[:, None], bearings_deg[None, :]) < half_angle_deg
