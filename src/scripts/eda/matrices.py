"""Node-level inputs shared by the spatio-temporal notebooks (07 and 06).

The masking approximates D-032 without its wind evidence; silver applies D-032
exactly.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import polars as pl

from scripts.eda import target as tq
from scripts.eda.bronze import scan
from scripts.eda.nodes import CONJUNTO, NODE, PLANT, membership, month_starts, node_of
from scripts.eda.structure import circular_mean_deg
from scripts.utils.identifiers import normalize_ceg
from scripts.utils.paths import DataPaths

FC = "fator_capacidade_geracao_eolica_solar"
NODES = "constrained_off_eolica_usina_conjunto"
DETAIL = "constrained_off_eolica_detalhamento_usina"
FARMS, REGIONS = "sigel_parques", "sigel_regiao_interferencia"

TIME = "din_instante"
GEN, CAP = "val_geracaoverificada", "val_capacidadeinstalada"
HOUR = timedelta(hours=1)

STUCK_MIN_HOURS = 3
RATED_SHARE = 0.95
OUTAGE_MIN_HOURS = 24
MAX_CAPACITY_FACTOR = 1.02


def masked_capacity_factor(
    paths: DataPaths, start: datetime, end: datetime
) -> pl.DataFrame:
    """Hourly capacity factor per ONS node in ``[start, end)``, with a ``masked`` flag.

    Times are ONS naive Brasília time. Masked: curtailed hours, stuck runs, outage
    zero runs, capacity factors outside [0, MAX_CAPACITY_FACTOR] and missing
    values. Columns include ``id_ons``, ``din_instante``, ``capacity_factor``,
    ``masked`` and the collector coordinates.
    """
    in_period = pl.col(TIME).is_between(start, end, closed="left")
    columns = [
        TIME,
        "id_ons",
        "nom_tipousina",
        GEN,
        CAP,
        "val_latitudesecoletora",
        "val_longitudesecoletora",
    ]
    fc = (
        scan(paths, FC, columns)
        .filter(
            (pl.col("nom_tipousina") == "Eólica")
            & in_period
            & pl.col(GEN).is_not_null()
        )
        .drop("nom_tipousina")
    )

    # Curtailed hours, month by month to bound memory.
    coff = scan(paths, NODES, [TIME, "id_ons", "val_geracaolimitada"])
    limited = pl.concat(
        [
            tq.hourly_limits(
                coff.filter(
                    pl.col(TIME).is_between(
                        s, (s + timedelta(days=32)).replace(day=1), closed="left"
                    )
                )
            )
            .filter(pl.col("limited_any"))
            .select(pl.col(NODE).alias("id_ons"), TIME)
            .collect(engine="streaming")
            for s in month_starts(start, end - HOUR)
        ]
    ).with_columns(pl.lit(True).alias("curtailed"))

    runs = tq.constant_runs(fc, "id_ons", GEN, HOUR).collect(engine="streaming")
    run_flags = (
        runs.filter(
            ((pl.col("value") != 0) & (pl.col("hours") >= STUCK_MIN_HOURS))
            | ((pl.col("value") == 0) & (pl.col("hours") >= OUTAGE_MIN_HOURS))
        )
        .with_columns(
            pl.datetime_ranges("start", "end", interval="1h", time_unit="ns").alias(
                TIME
            )
        )
        .explode(TIME)
        .select("id_ons", TIME, pl.col("value").alias("run_value"))
    )

    return (
        fc.collect(engine="streaming")
        .join(limited, on=["id_ons", TIME], how="left")
        .join(run_flags, on=["id_ons", TIME], how="left")
        .with_columns((pl.col(GEN) / pl.col(CAP)).alias("capacity_factor"))
        .with_columns(
            (
                pl.col("curtailed").fill_null(False)
                | (
                    pl.col("run_value").is_not_null()
                    & (
                        (pl.col("run_value") == 0)
                        | (pl.col("capacity_factor") < RATED_SHARE)
                    )
                )
                | ~pl.col("capacity_factor").is_between(0, MAX_CAPACITY_FACTOR)
                | pl.col("capacity_factor").is_null()
            ).alias("masked")
        )
    )


def usable_nodes(
    capacity_factor: pl.DataFrame, hours: int, min_share: float
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """``(all nodes, kept nodes)`` with usable hours and latest collector position.

    Kept: at least ``min_share`` of ``hours`` unmasked and a known position.
    """
    usable = (
        capacity_factor.sort("id_ons", TIME)
        .group_by("id_ons", maintain_order=True)
        .agg(
            (~pl.col("masked")).sum().alias("usable_hours"),
            pl.col("val_latitudesecoletora").drop_nulls().last().alias("latitude"),
            pl.col("val_longitudesecoletora").drop_nulls().last().alias("longitude"),
        )
        .with_columns((pl.col("usable_hours") / hours).alias("usable_share"))
    )
    kept = usable.filter(
        (pl.col("usable_share") >= min_share) & pl.col("latitude").is_not_null()
    ).sort("id_ons")

    return usable, kept


def _name_key(column: str) -> pl.Expr:
    return (
        pl.col(column).str.to_lowercase().str.strip_chars().str.replace_all(r"\s+", " ")
    )


def sigel_node_directions(
    paths: DataPaths, start: datetime, end: datetime
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Prevailing wind direction (**from**, degrees) of each node's farms, and counts.

    SIGEL interference regions link to farms by name (only names with one CEG),
    farms to ONS plants by CEG, plants to the nodes they were published under in
    ``[start, end)``. A node's direction is the circular mean of its farms'.
    """
    regions = pl.read_parquet(
        paths.bronze / REGIONS / "*.parquet", columns=["NOME_EOL", "DIRECAO_PREDO"]
    )
    farms = pl.read_parquet(paths.bronze / FARMS / "*.parquet", columns=["Nome", "CEG"])
    farm_ceg = (
        farms.select(
            _name_key("Nome").alias("name"),
            normalize_ceg(pl.col("CEG")).alias("ceg_key"),
        )
        .drop_nulls()
        .unique()
        .filter(pl.len().over("name") == 1)  # names shared by several CEGs: ambiguous
    )
    farm_direction = (
        regions.filter(pl.col("DIRECAO_PREDO").is_between(0, 360))
        .select(_name_key("NOME_EOL").alias("name"), "DIRECAO_PREDO")
        .join(farm_ceg, on="name")
        .unique(["ceg_key", "DIRECAO_PREDO"])
    )

    detail = scan(paths, DETAIL, [TIME, PLANT, CONJUNTO, "ceg"]).filter(
        pl.col(TIME).is_between(start, end, closed="left")
    )
    plant_nodes = (
        membership(detail.select(TIME, PLANT, CONJUNTO))
        .with_columns(node_of(pl.col(PLANT), pl.col(CONJUNTO)).alias(NODE))
        .select(PLANT, NODE)
        .unique()
    )
    plant_ceg = (
        detail.group_by(PLANT)
        .agg(pl.col("ceg").drop_nulls().first())
        .collect(engine="streaming")
        .select(PLANT, normalize_ceg(pl.col("ceg")).alias("ceg_key"))
    )
    directions = (
        plant_nodes.join(plant_ceg, on=PLANT)
        .join(farm_direction, on="ceg_key")
        .group_by(NODE)
        .agg(
            circular_mean_deg(pl.col("DIRECAO_PREDO")).alias("wind_from_deg"),
            pl.len().alias("farms"),
        )
        .sort(NODE)
    )
    counts = {
        "regions with a valid direction": int(
            regions["DIRECAO_PREDO"].is_between(0, 360).sum()
        ),
        "regions linked to a CEG": farm_direction.height,
    }

    return directions, counts


SOUTH_STATES = ("RS", "SC", "PR")


def node_regions(fc: pl.LazyFrame, start: datetime, end: datetime) -> pl.DataFrame:
    """State and region (``Sul`` or ``Nordeste``) of each wind node in ``[start, end)``.

    ``fc`` is the target table (``id_ons``, ``id_estado``, ``nom_tipousina``,
    ``din_instante``). A node keeps one state over time, so its last state is used.
    The few nodes outside the two (one each in the Norte and Sudeste subsystems)
    sit in Maranhão and Bahia, under the same trade winds, so they count as
    ``Nordeste``.
    """
    return (
        fc.filter(
            (pl.col("nom_tipousina") == "Eólica")
            & pl.col(TIME).is_between(start, end, closed="left")
        )
        .group_by("id_ons")
        .agg(pl.col("id_estado").drop_nulls().last().alias("state"))
        .with_columns(
            pl.when(pl.col("state").is_in(SOUTH_STATES))
            .then(pl.lit("Sul"))
            .otherwise(pl.lit("Nordeste"))
            .alias("region")
        )
        .rename({"id_ons": NODE})
        .sort(NODE)
        .collect(engine="streaming")
    )
