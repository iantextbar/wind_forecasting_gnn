"""What a graph node should be: plants, ONS conjuntos, or stable groups of them.

ONS publishes the capacity-factor target per conjunto (a cluster of plants sharing
a connection) or per standalone plant. Conjuntos are reorganized over time: plants
move between them, and a conjunto can split, merge or change its id. The
plant-detail table (``constrained_off_eolica_detalhamento_usina``, half-hourly from
2021-10) records each plant's conjunto at every step, which is what these functions
use.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta

import polars as pl

from scripts.silver.config import SilverConfig

# Re-exported: the notebooks and tests use them from here.
from scripts.silver.nodes import (  # noqa: F401
    membership,
    node_of,
    stable_groups,
)
from scripts.silver.nodes import turbine_centres as group_turbine_centres
from scripts.utils.geo import weighted_centre  # noqa: F401
from scripts.utils.identifiers import normalize_ceg

PLANT = "id_ons"
CONJUNTO = "id_ons_conjuntousina"
TIME = "din_instante"
GENERATION = "val_geracaoverificada"
CAPACITY = "val_capacidadeinstalada"
NODE = "node"
GROUP = "stable_group"

# Decided values (D-007), defined once in the silver config.
NODE_ALIASES: dict[str, str] = dict(SilverConfig.node_aliases)
SIGEL_OPERATING: tuple[str, ...] = SilverConfig.sigel_operating


def long_gaps(
    lf: pl.LazyFrame, entity: str, step: timedelta, min_gap: timedelta
) -> pl.DataFrame:
    """Gaps of at least ``min_gap`` missing time inside each entity's series.

    Columns: entity, ``last_before`` and ``first_after`` (timestamps bounding the
    gap), ``missing`` (duration without rows).
    """
    return (
        lf.select(entity, TIME)
        .unique()
        .sort(entity, TIME)
        .with_columns(pl.col(TIME).shift(1).over(entity).alias("last_before"))
        .with_columns((pl.col(TIME) - pl.col("last_before") - step).alias("missing"))
        .filter(pl.col("missing") >= min_gap)
        .select(entity, "last_before", pl.col(TIME).alias("first_after"), "missing")
        .collect(engine="streaming")
    )


def explain_gaps(gaps: pl.DataFrame, pairs: pl.DataFrame, entity: str) -> pl.DataFrame:
    """Whether each node's plants kept producing under another node during a gap.

    For each gap of node ``n`` (column ``entity`` of ``gaps``, rows of
    :func:`long_gaps`): the plants published under ``n`` when the gap started, and
    how many of them were published under another node for part of the gap.

    Adds ``plants_before`` and ``plants_elsewhere_during_gap``. A gap during which
    the plants were elsewhere is a reorganization, not missing data.
    """
    published = pairs.with_columns(node_of(pl.col(PLANT), pl.col(CONJUNTO)).alias(NODE))

    rows = []
    for gap in gaps.iter_rows(named=True):
        start, end, node = gap["last_before"], gap["first_after"], gap[entity]
        before = published.filter(
            (pl.col(NODE) == node)
            & (pl.col("first") <= start)
            & (pl.col("last") >= start)
        )[PLANT]
        elsewhere = published.filter(
            pl.col(PLANT).is_in(before.implode())
            & (pl.col(NODE) != node)
            & (pl.col("first") < end)
            & (pl.col("last") > start)
        )[PLANT].n_unique()
        rows.append(
            gap
            | {"plants_before": before.len(), "plants_elsewhere_during_gap": elsewhere}
        )

    return pl.DataFrame(rows)


def hourly_node_output(detail: pl.LazyFrame) -> pl.LazyFrame:
    """Plant-detail output summed to the ONS node and averaged to the hour (MWmed).

    Half-hours are averaged, not summed: both tables publish mean power. Output
    labels follow the ONS interval-start convention (D-030), so an hour's label is
    the label of its first half-hour. ``half_hours`` counts how many were present.
    """
    return (
        detail.with_columns(node_of(pl.col(PLANT), pl.col(CONJUNTO)).alias(NODE))
        .group_by(NODE, TIME)
        .agg(pl.col(GENERATION).sum().alias("half_hour_mw"))
        .group_by(NODE, pl.col(TIME).dt.truncate("1h"))
        .agg(
            pl.col("half_hour_mw").mean().alias("detail_mw"),
            pl.len().alias("half_hours"),
        )
    )


def month_starts(start: datetime, end: datetime) -> list[datetime]:
    """First instant of each month from ``start``'s month to ``end``'s."""
    months = pl.datetime_range(start, end, interval="1mo", eager=True)
    return [m.replace(day=1) for m in months.dt.truncate("1mo")]


def published_nodes(
    pairs: pl.DataFrame, aliases: Mapping[str, str] | None = None
) -> pl.DataFrame:
    """Rows of :func:`membership` with ``node``: the ONS node, after ``aliases``."""
    node = node_of(pl.col(PLANT), pl.col(CONJUNTO))
    if aliases:
        node = node.replace(dict(aliases))

    return pairs.with_columns(node.alias(NODE))


def group_composition(
    pairs: pl.DataFrame,
    groups: pl.DataFrame,
    at: datetime,
    aliases: Mapping[str, str] | None = None,
) -> pl.DataFrame:
    """How each stable group is made up: plants, ONS nodes, and plants that joined.

    Args:
        pairs: rows of :func:`membership`.
        groups: output of :func:`stable_groups` (same ``aliases``).
        at: instant at which to count the ONS nodes holding the group's plants.
        aliases: as in :func:`stable_groups`.

    Returns:
        One row per group with plant detail: ``plants``, ``node_ids`` (ONS node ids
        its plants were ever published under), ``nodes_at`` (ONS nodes holding its
        plants at ``at``; 0 if none was published then) and ``plants_joined``
        (plants first published after the group's first plant, i.e. added later).
    """
    published = published_nodes(pairs, aliases).join(groups, on=NODE)
    plant_first = published.group_by(GROUP, PLANT).agg(pl.col("first").min())
    joined = plant_first.group_by(GROUP).agg(
        pl.len().alias("plants"),
        (pl.col("first") > pl.col("first").min()).sum().alias("plants_joined"),
    )
    spans_at = (pl.col("first") <= at) & (pl.col("last") >= at)

    return (
        published.group_by(GROUP)
        .agg(
            pl.col(NODE).n_unique().alias("node_ids"),
            pl.col(NODE).filter(spans_at).n_unique().alias("nodes_at"),
        )
        .join(joined, on=GROUP)
        .select(GROUP, "plants", "node_ids", "nodes_at", "plants_joined")
        .sort(GROUP)
    )


def turbine_centres(
    turbines: pl.DataFrame,
    plant_groups: pl.DataFrame,
    statuses: Sequence[str] = SIGEL_OPERATING,
) -> pl.DataFrame:
    """Capacity-weighted turbine centre of each group and how far its turbines spread.

    SIGEL is a current snapshot, so this is today's layout: it ignores when each
    turbine was commissioned.

    Args:
        turbines: SIGEL turbines (``sigel_aerogeradores``): ``CEG``, ``OPERACAO``,
            ``POT_MW`` (rated power, MW), ``geometry_y`` / ``geometry_x`` (latitude
            / longitude, degrees).
        plant_groups: ``ceg_key`` (:func:`normalize_ceg`) and ``stable_group``.
        statuses: ``OPERACAO`` values that count as operating.

    Returns:
        Per group: ``latitude``, ``longitude`` (degrees), ``turbines``, ``mw``,
        ``radius_km`` (farthest turbine from the centre) and ``r90_km`` (90th
        percentile of the distances).
    """
    located = (
        turbines.filter(pl.col("OPERACAO").is_in(list(statuses)))
        .with_columns(normalize_ceg(pl.col("CEG")).alias("ceg_key"))
        .join(plant_groups.unique("ceg_key"), on="ceg_key")
        .select(
            GROUP,
            pl.col("POT_MW").alias("rated_mw"),
            pl.col("geometry_y").alias("latitude"),
            pl.col("geometry_x").alias("longitude"),
        )
    )

    return (
        group_turbine_centres(located)
        .rename({"turbine_mw": "mw"})
        .select(GROUP, "latitude", "longitude", "turbines", "mw", "radius_km", "r90_km")
        .sort(GROUP)
    )
