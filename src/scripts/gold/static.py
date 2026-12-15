"""Arrays that do not change with time: the node table and pairwise geometry."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from scripts.silver.build import Reader
from scripts.utils.geo import bearing_deg, haversine_km

GROUP = "stable_group"
NODE_COLUMNS = (
    GROUP,
    "region",
    "state",
    "latitude",
    "longitude",
    "position_source",
    "prevailing_from_deg",
)


@dataclass(frozen=True)
class StaticSpec:
    """Unit and meaning of one array of :func:`geometry`."""

    unit: str
    description: str


GEOMETRY: dict[str, StaticSpec] = {
    "distance_km": StaticSpec(
        "km", "great-circle distance between node centres, [dst, src]; diagonal 0"
    ),
    "bearing_deg": StaticSpec(
        "deg",
        "initial bearing from src to dst, clockwise from north, [dst, src]; "
        "NaN where the two positions coincide (the diagonal)",
    ),
}


def node_table(reader: Reader) -> pl.DataFrame:
    """The usable groups, one row each, ordered by ``stable_group``.

    Row k is column k of every gold array. A group without a SIGEL direction keeps
    a null ``prevailing_from_deg``: its stand-in is fitted on the training range,
    so the edge builder computes it. Two groups at one position are refused: no
    direction joins them, so a direction-driven edge builder has nothing to use.
    The ``ons_collector`` fallback makes this possible (groups on one collector).
    """
    nodes = (
        reader.silver("nodes", (*NODE_COLUMNS, "usable"))
        .filter(pl.col("usable"))
        .select(NODE_COLUMNS)
        .sort(GROUP)
        .collect()
    )

    unplaced = nodes.filter(
        pl.col("latitude").is_null() | pl.col("longitude").is_null()
    )
    if unplaced.height:
        raise ValueError(
            f"usable groups without a position: {unplaced[GROUP].to_list()}"
        )

    shared = nodes.filter(pl.struct("latitude", "longitude").is_duplicated())
    if shared.height:
        raise ValueError(
            "usable groups sharing a position: "
            f"{shared.select(GROUP, 'latitude', 'longitude').rows()}"
        )

    return nodes


def geometry(nodes: pl.DataFrame) -> dict[str, np.ndarray]:
    """``distance_km`` and ``bearing_deg``, each float32 ``[N, N]``, ``[dst, src]``.

    ``nodes`` holds ``latitude`` and ``longitude`` (decimal degrees) in node order.
    Indexed like the edge masks (D-006): row is the destination, column the source,
    and the bearing is the direction of travel from source to destination. It is
    NaN wherever the two positions are equal (the diagonal, at least): there the
    formula returns an arbitrary angle from ``atan2(0, 0)``, not a direction.
    """
    n = nodes.height
    points = nodes.select("latitude", "longitude").with_row_index("node")
    dst = points.rename(lambda c: f"{c}_dst")
    src = points.rename(lambda c: f"{c}_src")
    ends = [
        pl.col("latitude_src"),
        pl.col("longitude_src"),
        pl.col("latitude_dst"),
        pl.col("longitude_dst"),
    ]
    pairs = (
        dst.join(src, how="cross")
        .sort("node_dst", "node_src")
        .select(
            haversine_km(*ends).alias("distance_km"),
            bearing_deg(*ends).alias("bearing_deg"),
            (
                (pl.col("latitude_src") == pl.col("latitude_dst"))
                & (pl.col("longitude_src") == pl.col("longitude_dst"))
            ).alias("same_position"),
        )
    )

    arrays = {
        name: pairs[name].to_numpy().astype(np.float32).reshape(n, n)
        for name in GEOMETRY
    }
    same = pairs["same_position"].to_numpy().reshape(n, n)
    arrays["distance_km"][same] = 0.0
    arrays["bearing_deg"][same] = np.nan

    return arrays
