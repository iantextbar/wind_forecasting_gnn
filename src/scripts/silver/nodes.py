"""Graph nodes: stable groups of ONS nodes, their plants, turbines and attributes.

A node is a stable group (D-007): the connected components of the graph joining each
plant to every ONS node it was published under, so a group's plants never move
between groups. Its position is the capacity-weighted centre of its operating SIGEL
turbines, fixed over time (D-038; the shift a time-varying centre would have is
measured, ``max_centre_shift_km``), and its prevailing wind direction is the circular
mean of its farms' SIGEL directions (D-004).
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping

import polars as pl

from scripts.silver.build import Built, Reader
from scripts.silver.config import SilverConfig
from scripts.silver.time import (
    HALF_HOUR,
    HOUR,
    month_windows,
    ons_interval_end,
)
from scripts.utils.geo import circular_mean_deg, haversine_km, weighted_centre
from scripts.utils.identifiers import normalize_ceg

logger = logging.getLogger(__name__)

PLANT = "id_ons"
CONJUNTO = "id_ons_conjuntousina"
ONS_TIME = "din_instante"
NODE = "node"
GROUP = "stable_group"

FC = "fator_capacidade_geracao_eolica_solar"
DETAIL = "constrained_off_eolica_detalhamento_usina"
TURBINES = "sigel_aerogeradores"
FARMS = "sigel_parques"
REGIONS = "sigel_regiao_interferencia"
WIND_TYPE = "Eólica"


def node_of(plant: pl.Expr, conjunto: pl.Expr) -> pl.Expr:
    """The ONS node a plant's output is published under: its conjunto, else itself."""
    return pl.coalesce(conjunto, plant)


def membership(detail: pl.LazyFrame) -> pl.DataFrame:
    """One row per (plant, conjunto) pair: first and last step, and row count.

    ``conjunto`` is null for plants dispatched on their own. A plant that leaves a
    conjunto and later returns shows as one pair spanning both stints. Times are
    as ``detail`` gives them.
    """
    return (
        detail.group_by(PLANT, CONJUNTO)
        .agg(
            pl.col(ONS_TIME).min().alias("first"),
            pl.col(ONS_TIME).max().alias("last"),
            pl.len().alias("rows"),
        )
        .sort(PLANT, "first")
        .collect(engine="streaming")
    )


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
        aliases: plant-detail node id → target node id, applied before grouping so
            a node spelled two ways is one node.

    Returns:
        Columns ``node`` (ONS node id) and ``stable_group`` (the smallest node id
        in its group), one row per node, sorted by node.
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

    # Label each group by its smallest node id. Every group holds at least one node,
    # since each plant is joined to one, so plant keys never become labels.
    roots = {n: find(n) for n in nodes}
    labels: dict[str, str] = {}
    for node in sorted(nodes):
        labels.setdefault(roots[node], node)

    return pl.DataFrame(
        {NODE: sorted(nodes), GROUP: [labels[roots[n]] for n in sorted(nodes)]},
        schema={NODE: pl.String, GROUP: pl.String},
    )


def target_rows(
    reader: Reader, config: SilverConfig, columns: list[str]
) -> pl.LazyFrame:
    """Wind rows of the target table inside the study period, phantom rows dropped.

    The phantom rows (D-007) are the null-generation rows of ``phantom_day``;
    ``columns`` must include ``val_geracaoverificada``.
    """
    phantom = (pl.col(ONS_TIME).dt.date() == config.phantom_day) & pl.col(
        "val_geracaoverificada"
    ).is_null()

    return (
        reader.bronze(FC, list({*columns, ONS_TIME, "nom_tipousina"}))
        .filter(
            (pl.col("nom_tipousina") == WIND_TYPE)
            & pl.col(ONS_TIME).is_between(
                config.study_start_local, config.study_end_local, closed="left"
            )
            & ~phantom
        )
        .drop("nom_tipousina")
    )


def detail_rows(
    reader: Reader, config: SilverConfig, columns: list[str]
) -> pl.LazyFrame:
    """Plant-detail rows inside the study period."""
    return reader.bronze(DETAIL, list({*columns, ONS_TIME})).filter(
        pl.col(ONS_TIME).is_between(
            config.study_start_local, config.study_end_local, closed="left"
        )
    )


def build_node_members(reader: Reader, config: SilverConfig) -> Built:
    """``node_members``: every ONS node, its stable group and its span in the target.

    Columns: ``node``, ``stable_group``, ``in_target``, ``first_time`` and
    ``last_time`` (labels of its first and last target hour; null if not in the
    target). A node is an *expected* member of its group between these two labels
    (D-038).
    """
    spans = (
        target_rows(reader, config, [PLANT, "val_geracaoverificada"])
        .group_by(PLANT)
        .agg(
            pl.col(ONS_TIME).min().alias("first"), pl.col(ONS_TIME).max().alias("last")
        )
        .select(
            pl.col(PLANT).alias(NODE),
            ons_interval_end("first", HOUR).alias("first_time"),
            ons_interval_end("last", HOUR).alias("last_time"),
        )
        .collect(engine="streaming")
    )
    pairs = membership(detail_rows(reader, config, [PLANT, CONJUNTO]))

    # Every target node is passed in: those without plant detail become their own
    # group, and adding one that already appears in ``pairs`` changes nothing.
    groups = stable_groups(pairs, spans[NODE].to_list(), dict(config.node_aliases))
    frame = groups.join(spans, on=NODE, how="left").with_columns(
        pl.col("first_time").is_not_null().alias("in_target")
    )

    in_target = frame.filter(pl.col("in_target"))
    counts = {
        "ons_nodes": frame.height,
        "ons_nodes_in_target": in_target.height,
        "stable_groups_with_target": in_target[GROUP].n_unique(),
    }
    logger.info("node_members: %s", counts)
    return Built(
        frame.select(NODE, GROUP, "in_target", "first_time", "last_time"), counts
    )


def build_plants(reader: Reader, config: SilverConfig) -> Built:
    """``plants``: every plant of the plant detail, its CEG and its stable group.

    Columns: ``plant``, ``ceg_key`` (:func:`normalize_ceg`; null if the plant has
    none), ``stable_group``, ``first_time`` and ``last_time`` (labels of its first
    and last half-hour in the detail). ``first_time`` stands for when the plant
    joined its group (D-038): it is when ONS started publishing it.
    """
    detail = detail_rows(reader, config, [PLANT, CONJUNTO, "ceg"])
    aliases = dict(config.node_aliases)
    pairs = membership(detail.select(PLANT, CONJUNTO, ONS_TIME))
    ceg = (
        detail.group_by(PLANT)
        .agg(pl.col("ceg").drop_nulls().first())
        .select(PLANT, normalize_ceg(pl.col("ceg")).alias("ceg_key"))
        .collect(engine="streaming")
    )
    members = reader.silver("node_members", [NODE, GROUP]).collect()

    plant_groups = (
        pairs.with_columns(
            node_of(pl.col(PLANT), pl.col(CONJUNTO)).replace(aliases).alias(NODE)
        )
        .join(members, on=NODE, how="left")
        .group_by(PLANT)
        .agg(
            pl.col(GROUP).drop_nulls().unique().alias("groups"),
            pl.col("first").min(),
            pl.col("last").max(),
        )
    )
    # By construction a plant's nodes are all in one group; more would be a bug.
    if (split := plant_groups.filter(pl.col("groups").list.len() != 1)).height:
        raise ValueError(f"plants not in exactly one group: {split.rows()[:5]}")

    frame = plant_groups.join(ceg, on=PLANT, how="left").select(
        pl.col(PLANT).alias("plant"),
        "ceg_key",
        pl.col("groups").list.first().alias(GROUP),
        ons_interval_end("first", HALF_HOUR).alias("first_time"),
        ons_interval_end("last", HALF_HOUR).alias("last_time"),
    )

    counts = {
        "plants": frame.height,
        "plants_without_ceg": frame["ceg_key"].null_count(),
    }
    logger.info("plants: %s", counts)
    return Built(frame, counts)


def build_turbines(reader: Reader, config: SilverConfig) -> Built:
    """``turbines``: SIGEL turbines, one current record each, linked to their group.

    SIGEL is a current snapshot with no history: a turbine listed twice is the same
    turbine recorded under two updates (often the licensed plan and the built
    model), so the latest update is kept. Columns: ``ceg_key``, ``turbine``
    (``DEN_AEG``), ``stable_group`` (null if no ONS plant has the CEG),
    ``plant_first_time`` (earliest ``first_time`` of the plants with the CEG),
    ``operating``, ``rated_mw`` (null outside ``turbine_mw_range``),
    ``hub_height_m``, ``rotor_diameter_m``, ``latitude``, ``longitude``
    (degrees), ``updated_at``.
    """
    raw = reader.bronze(
        TURBINES,
        [
            "CEG",
            "DEN_AEG",
            "OPERACAO",
            "POT_MW",
            "ALT_TORRE",
            "DIAM_ROTOR",
            "geometry_y",
            "geometry_x",
            "DATA_ATUALIZACAO",
            "OBJECTID",
        ],
    ).collect()
    plants = reader.silver("plants", ["ceg_key", GROUP, "first_time"]).collect()

    keyed = raw.with_columns(normalize_ceg(pl.col("CEG")).alias("ceg_key"))
    no_ceg = keyed["ceg_key"].null_count()
    # Latest record per turbine; OBJECTID breaks ties, so the choice is deterministic.
    current = (
        keyed.drop_nulls("ceg_key")
        .sort("DATA_ATUALIZACAO", "OBJECTID", descending=True, nulls_last=True)
        .unique(["ceg_key", "DEN_AEG"], keep="first", maintain_order=True)
    )
    low, high = config.turbine_mw_range
    rated_ok = pl.col("POT_MW").is_between(low, high)

    ceg_groups = (
        plants.drop_nulls("ceg_key")
        .group_by("ceg_key")
        .agg(
            pl.col(GROUP).unique().alias("groups"),
            pl.col("first_time").min().alias("plant_first_time"),
        )
    )
    if (split := ceg_groups.filter(pl.col("groups").list.len() > 1)).height:
        raise ValueError(f"CEGs in several groups: {split.rows()[:5]}")

    frame = current.join(ceg_groups, on="ceg_key", how="left").select(
        "ceg_key",
        pl.col("DEN_AEG").alias("turbine"),
        pl.col("groups").list.first().alias(GROUP),
        "plant_first_time",
        pl.col("OPERACAO")
        .is_in(config.sigel_operating)
        .fill_null(False)
        .alias("operating"),
        pl.when(rated_ok).then(pl.col("POT_MW")).alias("rated_mw"),
        pl.col("ALT_TORRE").alias("hub_height_m"),
        pl.col("DIAM_ROTOR").alias("rotor_diameter_m"),
        pl.col("geometry_y").alias("latitude"),
        pl.col("geometry_x").alias("longitude"),
        pl.col("DATA_ATUALIZACAO").cast(pl.Datetime("us", "UTC")).alias("updated_at"),
    )

    counts = {
        "turbine_records": raw.height,
        "dropped_without_ceg": no_ceg,
        "dropped_older_record": keyed.height - no_ceg - current.height,
        "turbines": frame.height,
        "rated_mw_out_of_range_set_null": int(
            (~current.select(rated_ok).to_series()).sum()
        ),
        "turbines_linked_to_a_group": frame[GROUP].is_not_null().sum(),
    }
    logger.info("turbines: %s", counts)
    return Built(frame, counts)


def build_nodes(reader: Reader, config: SilverConfig) -> Built:
    """``nodes``: one row per stable group with target rows.

    Columns: ``stable_group``, ``members`` (ONS nodes in the target), ``usable``
    (some capacity is published in the study period), ``state``, ``region``
    (``Sul`` or ``Nordeste``), ``latitude``, ``longitude`` (degrees),
    ``position_source`` (``sigel_turbines`` or ``ons_collector``), ``turbines``,
    ``turbine_mw``, ``radius_km`` and ``r90_km`` (farthest and 90th-percentile
    turbine distance from the centre), ``max_centre_shift_km`` (largest distance
    between the fixed centre and the centre of the turbines whose plants had
    joined by each month), ``prevailing_from_deg`` (where the wind usually comes
    from, degrees clockwise from north) and ``direction_farms``.
    """
    members = reader.silver("node_members", [NODE, GROUP, "in_target"]).collect()
    members = members.filter(pl.col("in_target")).drop("in_target")
    turbines = reader.silver(
        "turbines",
        [GROUP, "operating", "rated_mw", "latitude", "longitude", "plant_first_time"],
    ).collect()
    located = turbines.filter(
        pl.col("operating")
        & pl.col(GROUP).is_not_null()
        & pl.col("rated_mw").is_not_null()
    )

    attributes = _target_attributes(reader, config, members)
    centres = turbine_centres(located)
    collectors = _collector_centres(attributes)
    shifts = _centre_shifts(located, centres, config)
    directions = _prevailing_directions(reader, config)

    groups = members.group_by(GROUP).agg(pl.len().alias("members"))
    frame = (
        groups.join(attributes.group_by(GROUP).agg(_group_attributes()), on=GROUP)
        .join(centres, on=GROUP, how="left")
        .join(collectors, on=GROUP, how="left", suffix="_collector")
        .join(shifts, on=GROUP, how="left")
        .join(directions, on=GROUP, how="left")
        .with_columns(
            pl.when(pl.col("state").is_in(config.south_states))
            .then(pl.lit("Sul"))
            .otherwise(pl.lit("Nordeste"))
            .alias("region"),
            pl.when(pl.col("latitude").is_not_null())
            .then(pl.lit("sigel_turbines"))
            .when(pl.col("latitude_collector").is_not_null())
            .then(pl.lit("ons_collector"))
            .alias("position_source"),
            pl.coalesce("latitude", "latitude_collector").alias("latitude"),
            pl.coalesce("longitude", "longitude_collector").alias("longitude"),
            pl.col("turbines").fill_null(0),
            pl.col("direction_farms").fill_null(0),
        )
        .select(
            GROUP,
            "members",
            "usable",
            "state",
            "region",
            "latitude",
            "longitude",
            "position_source",
            "turbines",
            "turbine_mw",
            "radius_km",
            "r90_km",
            "max_centre_shift_km",
            "prevailing_from_deg",
            "direction_farms",
        )
    )

    counts = {
        "groups": frame.height,
        "usable": int(frame["usable"].sum()),
        "positioned_by_turbines": int(
            (frame["position_source"] == "sigel_turbines").sum()
        ),
        "positioned_by_collectors": int(
            (frame["position_source"] == "ons_collector").sum()
        ),
        "without_position": frame["position_source"].null_count(),
        "without_direction": int((frame["direction_farms"] == 0).sum()),
    }
    logger.info("nodes: %s", counts)
    shift = frame["max_centre_shift_km"].drop_nulls()
    if shift.len():
        logger.info(
            "nodes: centre shift km: median %.2f, 90%% %.2f, max %.2f",
            shift.median(),
            shift.quantile(0.9),
            shift.max(),
        )
    return Built(frame, counts)


def _target_attributes(
    reader: Reader, config: SilverConfig, members: pl.DataFrame
) -> pl.DataFrame:
    """Per ONS node in the target: its group, last state, last collector position
    and last capacity (MW), and whether any capacity is published."""
    columns = [
        PLANT,
        "val_geracaoverificada",
        "id_estado",
        "val_latitudesecoletora",
        "val_longitudesecoletora",
        "val_capacidadeinstalada",
    ]
    last = [pl.col(c).sort_by(ONS_TIME).drop_nulls().last() for c in columns[2:]]

    return (
        target_rows(reader, config, columns)
        .group_by(PLANT)
        .agg(*last)
        .collect(engine="streaming")
        .rename({PLANT: NODE})
        .join(members, on=NODE)
    )


def _group_attributes() -> list[pl.Expr]:
    return [
        pl.col("val_capacidadeinstalada").is_not_null().any().alias("usable"),
        # A group's nodes share a state in practice; the most common one is kept.
        pl.col("id_estado").drop_nulls().mode().sort().first().alias("state"),
    ]


def turbine_centres(located: pl.DataFrame) -> pl.DataFrame:
    """Capacity-weighted centre of each group's turbines, and how far they spread.

    Args:
        located: one row per turbine: ``stable_group``, ``rated_mw`` (weight),
            ``latitude``, ``longitude`` (degrees).

    Returns:
        Per group: ``latitude``, ``longitude``, ``turbines``, ``turbine_mw``,
        ``radius_km`` (farthest turbine from the centre) and ``r90_km`` (90th
        percentile of the distances).
    """
    centres = weighted_centre(located, GROUP, "rated_mw", "latitude", "longitude")
    distance = haversine_km(
        pl.col("latitude"),
        pl.col("longitude"),
        pl.col("centre_lat"),
        pl.col("centre_lon"),
    )

    return (
        located.join(
            centres.rename({"latitude": "centre_lat", "longitude": "centre_lon"}),
            on=GROUP,
        )
        .with_columns(distance.alias("km"))
        .group_by(GROUP)
        .agg(
            pl.col("centre_lat").first().alias("latitude"),
            pl.col("centre_lon").first().alias("longitude"),
            pl.len().alias("turbines"),
            pl.col("rated_mw").sum().alias("turbine_mw"),
            pl.col("km").max().alias("radius_km"),
            pl.col("km").quantile(0.9).alias("r90_km"),
        )
    )


def _collector_centres(attributes: pl.DataFrame) -> pl.DataFrame:
    """Fallback position: members' collector points, weighted by last capacity."""
    usable = attributes.drop_nulls(
        ["val_latitudesecoletora", "val_longitudesecoletora", "val_capacidadeinstalada"]
    ).filter(pl.col("val_capacidadeinstalada") > 0)

    return weighted_centre(
        usable,
        GROUP,
        "val_capacidadeinstalada",
        "val_latitudesecoletora",
        "val_longitudesecoletora",
    )


def _centre_shifts(
    located: pl.DataFrame, centres: pl.DataFrame, config: SilverConfig
) -> pl.DataFrame:
    """Largest distance (km) between the fixed centre and the month-by-month centre.

    The month-by-month centre counts the turbines of plants that had joined by the
    end of the month. Turbines whose plant never appears in the detail have no
    group and are not in ``located``.
    """
    months = pl.DataFrame({"month_end": [w.end for w in month_windows(config)]})
    joined = located.join(months, how="cross").filter(
        pl.col("plant_first_time") < pl.col("month_end")
    )
    monthly = weighted_centre(
        joined, [GROUP, "month_end"], "rated_mw", "latitude", "longitude"
    )

    return (
        monthly.join(
            centres.select(GROUP, "latitude", "longitude"), on=GROUP, suffix="_fixed"
        )
        .with_columns(
            haversine_km(
                pl.col("latitude"),
                pl.col("longitude"),
                pl.col("latitude_fixed"),
                pl.col("longitude_fixed"),
            ).alias("shift_km")
        )
        .group_by(GROUP)
        .agg(pl.col("shift_km").max().alias("max_centre_shift_km"))
    )


def _name_key(column: str) -> pl.Expr:
    return (
        pl.col(column).str.to_lowercase().str.strip_chars().str.replace_all(r"\s+", " ")
    )


def _prevailing_directions(reader: Reader, config: SilverConfig) -> pl.DataFrame:
    """Circular mean of the SIGEL prevailing directions of each group's farms.

    Interference regions name their farm but carry no CEG; the farm layer maps
    names to CEGs, and only names with one CEG are used (a shared name is
    ambiguous). Directions outside [0, 360] (one invalid value) and missing ones
    (188 regions) are left out.
    """
    regions = reader.bronze(REGIONS, ["NOME_EOL", "DIRECAO_PREDO"]).collect()
    farms = reader.bronze(FARMS, ["Nome", "CEG"]).collect()
    plants = reader.silver("plants", ["ceg_key", GROUP]).collect()

    farm_ceg = (
        farms.select(
            _name_key("Nome").alias("name"),
            normalize_ceg(pl.col("CEG")).alias("ceg_key"),
        )
        .drop_nulls()
        .unique()
        .filter(pl.len().over("name") == 1)
    )
    farm_direction = (
        regions.filter(pl.col("DIRECAO_PREDO").is_between(0, 360))
        .select(_name_key("NOME_EOL").alias("name"), "DIRECAO_PREDO")
        .join(farm_ceg, on="name")
        .unique(["ceg_key", "DIRECAO_PREDO"])
    )

    return (
        farm_direction.join(plants.drop_nulls().unique(), on="ceg_key")
        .group_by(GROUP)
        .agg(
            circular_mean_deg(pl.col("DIRECAO_PREDO")).alias("prevailing_from_deg"),
            pl.col("ceg_key").n_unique().alias("direction_farms"),
        )
    )
