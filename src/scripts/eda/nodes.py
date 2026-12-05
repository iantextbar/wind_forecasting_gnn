"""What a graph node should be: plants, ONS conjuntos, or stable groups of them.

ONS publishes the capacity-factor target per conjunto (a cluster of plants sharing
a connection) or per standalone plant. Conjuntos are reorganized over time: plants
move between them, and a conjunto can split, merge or change its id. The
plant-detail table (``constrained_off_eolica_detalhamento_usina``, half-hourly from
2021-10) records each plant's conjunto at every step, which is what these functions
use.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timedelta

import polars as pl

from scripts.eda.stations import haversine_km
from scripts.utils.identifiers import normalize_ceg

PLANT = "id_ons"
CONJUNTO = "id_ons_conjuntousina"
TIME = "din_instante"
GENERATION = "val_geracaoverificada"
CAPACITY = "val_capacidadeinstalada"
NODE = "node"
GROUP = "stable_group"

# One ONS node spelled two ways: the plant-detail table and the registry write
# ``CJU_BA4ECLA``, the target ``BA4ECLA`` (``02`` §1). Keys are plant-detail ids,
# values the target's. Explicit, not fuzzy: a near match can be a different node.
NODE_ALIASES: dict[str, str] = {"CJU_BA4ECLA": "BA4ECLA"}

# SIGEL codes a turbine's status inconsistently (``Sim`` and ``Operação`` both mean
# operating; ``1`` and null are ambiguous), and one CEG can mix statuses.
SIGEL_OPERATING: tuple[str, ...] = ("Sim", "Operação")


def membership(detail: pl.LazyFrame) -> pl.DataFrame:
    """One row per (plant, conjunto) pair: first and last step, and row count.

    ``conjunto`` is null for plants dispatched on their own. A plant that leaves a
    conjunto and later returns shows as one pair spanning both stints.
    """
    return (
        detail.group_by(PLANT, CONJUNTO)
        .agg(
            pl.col(TIME).min().alias("first"),
            pl.col(TIME).max().alias("last"),
            pl.len().alias("rows"),
        )
        .sort(PLANT, "first")
        .collect(engine="streaming")
    )


def node_of(plant: pl.Expr, conjunto: pl.Expr) -> pl.Expr:
    """The ONS node a plant's output is published under: its conjunto, else itself."""
    return pl.coalesce(conjunto, plant)


def stable_groups(
    pairs: pl.DataFrame,
    extra_nodes: Iterable[str] = (),
    aliases: Mapping[str, str] | None = None,
) -> pl.DataFrame:
    """Connected components of the plant–node membership graph over all time.

    Two ONS nodes fall in one group when some plant belonged to both at different
    times, directly or through a chain of such plants. A group's set of plants
    never changes, so its output is comparable across reorganizations.

    Args:
        pairs: rows of :func:`membership` (columns ``id_ons``,
            ``id_ons_conjuntousina``).
        extra_nodes: ONS node ids with no plant detail; each becomes its own group.
        aliases: plant-detail node id → target node id (e.g. :data:`NODE_ALIASES`),
            applied before grouping so a node spelled two ways is one node.

    Returns:
        Columns ``node`` (ONS node id) and ``stable_group`` (the smallest node id
        in its group), one row per node.
    """
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    # Plants are joined to their node; plant ids are prefixed so they never collide
    # with a node id (a standalone plant's node id *is* its plant id).
    aliases = aliases or {}
    nodes = {aliases.get(n, n) for n in extra_nodes}
    for plant, conjunto in pairs.select(PLANT, CONJUNTO).iter_rows():
        node = conjunto if conjunto is not None else plant
        node = aliases.get(node, node)
        nodes.add(node)
        union(f"plant:{plant}", node)

    rows = [{NODE: n, "stable_group": None} for n in sorted(nodes)]
    frame = pl.DataFrame(rows, schema={NODE: pl.String, "stable_group": pl.String})
    roots = {n: find(n) for n in nodes}

    # Label each group by its smallest node id. Every group holds at least one node,
    # since each plant is joined to one, so plant keys never become labels.
    labels: dict[str, str] = {}
    for node in sorted(nodes):
        labels.setdefault(roots[node], node)
    return frame.with_columns(
        pl.col(NODE)
        .replace_strict({n: labels[roots[n]] for n in nodes})
        .alias("stable_group")
    )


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


def weighted_centre(
    frame: pl.DataFrame, by: str | Sequence[str], weight: str, lat: str, lon: str
) -> pl.DataFrame:
    """Weight-averaged position per group (decimal degrees: ``latitude``,
    ``longitude``).

    Averaging degrees is accurate over the tens of km a node spans; it would not be
    across the antimeridian, which Brazil does not reach.
    """
    w = pl.col(weight)

    return frame.group_by(by).agg(
        ((pl.col(lat) * w).sum() / w.sum()).alias("latitude"),
        ((pl.col(lon) * w).sum() / w.sum()).alias("longitude"),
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
    )
    centres = weighted_centre(located, GROUP, "POT_MW", "geometry_y", "geometry_x")
    distance = haversine_km(
        pl.col("geometry_y"),
        pl.col("geometry_x"),
        pl.col("latitude"),
        pl.col("longitude"),
    )

    return (
        located.join(centres, on=GROUP)
        .with_columns(distance.alias("km"))
        .group_by(GROUP, "latitude", "longitude")
        .agg(
            pl.len().alias("turbines"),
            pl.col("POT_MW").sum().alias("mw"),
            pl.col("km").max().alias("radius_km"),
            pl.col("km").quantile(0.9).alias("r90_km"),
        )
        .sort(GROUP)
    )
