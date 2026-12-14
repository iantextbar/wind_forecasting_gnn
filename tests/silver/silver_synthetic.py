"""In-memory inputs for silver builds: a fake reader and a small synthetic network.

The synthetic data follows bronze's column names and dtypes (ONS times naive,
Brasília local, labelling the interval start), so builds run unchanged on it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta

import polars as pl

from scripts.silver import nodes, target
from scripts.silver.config import SilverConfig
from scripts.silver.target import CURTAILMENT
from scripts.silver.time import HALF_HOUR, study_window

START = datetime(2023, 1, 1)  # local, no daylight saving
HOURS = 12
CONFIG = replace(
    SilverConfig(),
    study_start_local=START,
    study_end_local=START + timedelta(hours=HOURS),
)


@dataclass
class FakeReader:
    """Serves bronze and silver tables from dicts of frames."""

    bronze_frames: dict[str, pl.DataFrame]
    silver_frames: dict[str, pl.DataFrame] = field(default_factory=dict)

    def bronze(self, source: str, columns: Sequence[str]) -> pl.LazyFrame:
        return self.bronze_frames[source].lazy().select(columns)

    def silver(self, table: str, columns: Sequence[str]) -> pl.LazyFrame:
        return self.silver_frames[table].lazy().select(columns)


@dataclass
class Node:
    """One ONS node of one plant, hour by hour (lists of length ``HOURS``).

    ``limit`` is the curtailment limit of both half-hours (None: not limited; a
    pair gives each half-hour its own), ``reason`` the limit's reason code (default
    ENE; a pair as for ``limit``), ``reference`` ONS's estimate, ``wind`` the
    plant's measured wind (m/s, None: no reading), ``wind_valid`` its validity
    flag, ``record`` whether the curtailment table has the hour, ``published`` whether
    the target has a row for it.
    """

    name: str
    gen: list[float | None]
    cap: list[float | None]
    limit: list[float | tuple[float | None, float | None] | None] | None = None
    reason: list[str | tuple[str, str]] | None = None
    reference: list[float | None] | None = None
    wind: list[float | None] | None = None
    wind_valid: list[bool] | None = None
    record: list[bool] | None = None
    published: list[bool] | None = None
    plant: str | None = None
    offset: int = 0  # hours after START of the node's first row

    def hours(self) -> list[datetime]:
        return [START + timedelta(hours=self.offset + h) for h in range(len(self.gen))]

    def value(self, attr: str, h: int, default):
        values = getattr(self, attr)
        return default if values is None else values[h]


def _pair(value: object) -> tuple:
    """One value per half-hour: a pair as it is, anything else twice."""
    return value if isinstance(value, tuple) else (value, value)


def bronze_frames(network: Sequence[Node]) -> dict[str, pl.DataFrame]:
    """Bronze tables (target, curtailment, plant detail) for ``network``."""
    fc, curtailment, detail = [], [], []
    for node in network:
        plant = node.plant or f"P_{node.name}"
        for h, time in enumerate(node.hours()):
            # An hour without a target row keeps its curtailment and detail rows.
            if node.value("published", h, True):
                fc.append(
                    {
                        "id_ons": node.name,
                        "nom_tipousina": "Eólica",
                        "din_instante": time,
                        "val_geracaoverificada": node.gen[h],
                        "val_capacidadeinstalada": node.cap[h],
                        "id_estado": "RN",
                        "val_latitudesecoletora": -5.0,
                        "val_longitudesecoletora": -36.0,
                    }
                )
            limit = node.value("limit", h, None)
            reason = node.value("reason", h, "ENE")
            halves = zip(
                (time, time + HALF_HOUR), _pair(limit), _pair(reason), strict=True
            )
            for half, half_limit, half_reason in halves:
                if node.value("record", h, True):
                    curtailment.append(
                        {
                            "id_ons": node.name,
                            "din_instante": half,
                            "val_geracao": node.gen[h],
                            "val_geracaolimitada": half_limit,
                            "val_geracaoreferencia": node.value(
                                "reference", h, node.gen[h]
                            ),
                            "cod_razaorestricao": None
                            if half_limit is None
                            else half_reason,
                        }
                    )
                detail.append(
                    {
                        "id_ons": plant,
                        "id_ons_conjuntousina": node.name,
                        "din_instante": half,
                        "ceg": f"EOL.CV.RN.{plant}",
                        "val_ventoverificado": node.value("wind", h, 8.0),
                        "flg_dadoventoinvalido": 0
                        if node.value("wind_valid", h, True)
                        else 1,
                    }
                )

    ns = pl.Datetime("ns")
    return {
        nodes.FC: pl.DataFrame(fc).with_columns(
            pl.col("din_instante").cast(ns),
            pl.col("val_geracaoverificada", "val_capacidadeinstalada").cast(pl.Float64),
        ),
        CURTAILMENT: pl.DataFrame(
            curtailment,
            schema={
                "id_ons": pl.String,
                "din_instante": ns,
                "val_geracao": pl.Float64,
                "val_geracaolimitada": pl.Float64,
                "val_geracaoreferencia": pl.Float64,
                "cod_razaorestricao": pl.String,
            },
        ),
        nodes.DETAIL: pl.DataFrame(detail).with_columns(
            pl.col("din_instante").cast(ns),
            pl.col("val_ventoverificado").cast(pl.Float64),
            pl.col("flg_dadoventoinvalido").cast(pl.Int32),
        ),
    }


def run_target_chain(
    network: Sequence[Node], config: SilverConfig = CONFIG
) -> FakeReader:
    """Builds node_members → ons_node_halfhour → ons_node_hour → node_hour in memory.

    Every group is usable. Returns the reader, whose ``silver_frames`` hold the
    outputs.
    """
    reader = FakeReader(bronze_frames(network))
    silver = reader.silver_frames
    silver["node_members"] = nodes.build_node_members(reader, config).frame
    silver["ons_node_halfhour"] = target.build_ons_node_halfhour(
        study_window(config, HALF_HOUR), None, reader, config
    ).frame

    spans = target.target_nodes(reader, config)
    silver["ons_node_hour"] = target.build_ons_node_hour(
        spans, spans, reader, config
    ).frame.sort("node", "time")

    groups = silver["node_members"].select("stable_group").unique()
    silver["nodes"] = groups.with_columns(usable=pl.lit(True))
    shared = target.group_context(reader, config)
    silver["node_hour"] = target.build_node_hour(
        study_window(config), shared, reader, config
    ).frame.sort("stable_group", "time")
    return reader
