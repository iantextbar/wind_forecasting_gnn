"""Node tables: groups, turbines, positions and prevailing directions (D-007, D-004)."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime

import polars as pl
import pytest
from silver_synthetic import CONFIG, HOURS, FakeReader, Node, bronze_frames

from scripts.silver import nodes

ARCGIS = pl.Datetime("ms", "UTC")
JOINED = datetime(2023, 1, 1, 3, 30, tzinfo=UTC)
LATER = datetime(2023, 2, 10, tzinfo=UTC)  # a plant joining in the second month


def turbine_rows(rows: list[dict]) -> pl.DataFrame:
    defaults = {
        "ALT_TORRE": 100.0,
        "DIAM_ROTOR": 150.0,
        "OBJECTID": 0,
        "DATA_ATUALIZACAO": datetime(2025, 1, 1, tzinfo=UTC),
    }
    frame = pl.DataFrame([defaults | r for r in rows])
    return frame.with_columns(
        pl.col("DATA_ATUALIZACAO").cast(ARCGIS),
        pl.col("POT_MW", "geometry_y", "geometry_x", "ALT_TORRE", "DIAM_ROTOR").cast(
            pl.Float64
        ),
    )


PLANTS = pl.DataFrame(
    {
        "plant": ["P1", "P2", "P3"],
        "ceg_key": ["EOLCVRN0001", "EOLCVRN0002", "EOLCVRN0003"],
        "stable_group": ["A", "A", "B"],
        "first_time": [JOINED, LATER, JOINED],
    }
)


def test_turbines_keep_the_latest_record_and_clean_values():
    raw = turbine_rows(
        [
            # The licensed plan (2022) and the built model (2025) of one turbine.
            {
                "CEG": "EOL.CV.RN.0001",
                "DEN_AEG": "T1",
                "OPERACAO": "Não",
                "POT_MW": 4.5,
                "geometry_y": -5.0,
                "geometry_x": -36.0,
                "DATA_ATUALIZACAO": datetime(2022, 3, 1, tzinfo=UTC),
            },
            {
                "CEG": "EOL.CV.RN.0001",
                "DEN_AEG": "T1",
                "OPERACAO": "Operação",
                "POT_MW": 6.0,
                "geometry_y": -5.0,
                "geometry_x": -36.0,
            },
            {
                "CEG": "EOL.CV.RN.0001",
                "DEN_AEG": "T2",
                "OPERACAO": None,
                "POT_MW": 4200.0,
                "geometry_y": -5.0,
                "geometry_x": -36.1,
            },
            {
                "CEG": None,
                "DEN_AEG": "X",
                "OPERACAO": "Sim",
                "POT_MW": 3.0,
                "geometry_y": -5.0,
                "geometry_x": -36.0,
            },
            {
                "CEG": "EOL.CV.RN.9999",
                "DEN_AEG": "T9",
                "OPERACAO": "Sim",
                "POT_MW": 3.0,
                "geometry_y": -5.0,
                "geometry_x": -36.0,
            },
        ]
    )
    reader = FakeReader({nodes.TURBINES: raw}, {"plants": PLANTS})

    built = nodes.build_turbines(reader, CONFIG)
    frame = built.frame.sort("ceg_key", "turbine")

    assert frame["turbine"].to_list() == ["T1", "T2", "T9"]
    assert frame["rated_mw"].to_list() == [6.0, None, 3.0]  # 4,200 is kW
    assert frame["operating"].to_list() == [True, False, True]  # null: unknown
    assert frame["stable_group"].to_list() == ["A", "A", None]  # 9999: no plant
    assert built.counts["dropped_older_record"] == 1
    assert built.counts["dropped_without_ceg"] == 1


def test_turbine_centre_is_capacity_weighted():
    located = pl.DataFrame(
        {
            "stable_group": ["A", "A"],
            "rated_mw": [1.0, 3.0],
            "latitude": [-5.0, -5.0],
            "longitude": [-36.0, -36.4],
        }
    )
    centre = nodes.turbine_centres(located)

    assert centre["longitude"][0] == pytest.approx(-36.3)
    assert centre["turbines"][0] == 2
    assert centre["radius_km"][0] == pytest.approx(0.3 * 110.8, rel=0.01)


def nodes_reader() -> FakeReader:
    network = [
        Node("A", [50.0 + h for h in range(HOURS)], [100.0] * HOURS, plant="P1"),
        Node("B", [20.0 + h for h in range(HOURS)], [40.0] * HOURS, plant="P3"),
    ]
    bronze = bronze_frames(network)
    bronze[nodes.FARMS] = pl.DataFrame(
        {
            "Nome": ["Farm One", "Farm Two", "Farm Three"],
            "CEG": ["EOL.CV.RN.0001", "EOL.CV.RN.0002", "EOL.CV.RN.0003"],
        }
    )
    bronze[nodes.REGIONS] = pl.DataFrame(
        {
            "NOME_EOL": ["farm one", "Farm  Two", "Farm Three", "Farm Three"],
            "DIRECAO_PREDO": [350.0, 10.0, 30545.0, None],
        }
    )
    turbines = pl.DataFrame(
        {
            "stable_group": ["A", "A", "A"],
            "operating": [True, True, True],
            "rated_mw": [3.0, 3.0, 2.0],
            "latitude": [-5.0, -5.0, -5.2],
            "longitude": [-36.0, -36.2, -36.0],
            # P2's turbine joins in February, moving the centre south.
            "plant_first_time": [JOINED, JOINED, LATER],
        }
    )
    reader = FakeReader(bronze, {"plants": PLANTS, "turbines": turbines})
    reader.silver_frames["node_members"] = nodes.build_node_members(
        reader, CONFIG
    ).frame
    return reader


def test_nodes_position_direction_and_fallback():
    # Three months, so the month-by-month centre sees P2 join (shift > 0).
    config = replace(CONFIG, study_end_local=datetime(2023, 3, 1))
    frame = nodes.build_nodes(nodes_reader(), config).frame.sort("stable_group")
    a, b = frame.row(0, named=True), frame.row(1, named=True)

    assert a["position_source"] == "sigel_turbines"
    assert a["latitude"] == pytest.approx((3 * -5.0 + 3 * -5.0 + 2 * -5.2) / 8)
    # 350° and 10° average to north, not to 180°.
    assert a["prevailing_from_deg"] % 360 == pytest.approx(0.0, abs=1e-9) or a[
        "prevailing_from_deg"
    ] == pytest.approx(360.0)
    assert a["direction_farms"] == 2
    assert a["max_centre_shift_km"] > 0  # the centre moved when P2 joined

    # B has no turbines: collector coordinates; its direction is invalid or missing.
    assert b["position_source"] == "ons_collector"
    assert (b["latitude"], b["longitude"]) == (-5.0, -36.0)
    assert b["prevailing_from_deg"] is None
    assert b["region"] == "Nordeste"
    assert b["usable"] is True
