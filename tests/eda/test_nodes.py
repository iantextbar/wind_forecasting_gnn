from datetime import datetime, timedelta

import polars as pl
import pytest

from scripts.eda.nodes import (
    explain_gaps,
    group_composition,
    hourly_node_output,
    long_gaps,
    membership,
    stable_groups,
    turbine_centres,
    weighted_centre,
)

HOUR = timedelta(hours=1)
T0 = datetime(2022, 1, 1)


def _detail(rows: list[tuple[str, str | None, int, float]]) -> pl.LazyFrame:
    """Rows of (plant, conjunto, half-hours after T0, MW)."""
    plants, conjuntos, steps, mw = zip(*rows, strict=True)
    return pl.LazyFrame(
        {
            "id_ons": plants,
            "id_ons_conjuntousina": conjuntos,
            "din_instante": [T0 + s * timedelta(minutes=30) for s in steps],
            "val_geracaoverificada": mw,
        },
        schema_overrides={"id_ons_conjuntousina": pl.String},
    )


def test_split_and_merged_conjuntos_form_one_stable_group():
    # P1 and P2 start in A; A splits into B (P1) and C (P2). X is standalone.
    detail = _detail(
        [
            ("P1", "A", 0, 1.0),
            ("P2", "A", 0, 1.0),
            ("P1", "B", 10, 1.0),
            ("P2", "C", 10, 1.0),
            ("X", None, 0, 1.0),
        ]
    )

    groups = stable_groups(membership(detail), extra_nodes=["Z"])

    assert dict(groups.iter_rows()) == {
        "A": "A",
        "B": "A",
        "C": "A",
        "X": "X",
        "Z": "Z",
    }


def test_standalone_plant_that_joins_a_conjunto_is_grouped_with_it():
    detail = _detail([("X", None, 0, 1.0), ("X", "D", 10, 1.0)])

    groups = stable_groups(membership(detail))

    assert groups["stable_group"].n_unique() == 1


def test_long_gaps_reports_only_gaps_at_least_the_threshold():
    times = [T0 + h * HOUR for h in (0, 1, 2, 5, 30)]
    lf = pl.LazyFrame({"node": ["A"] * 5, "din_instante": times})

    gaps = long_gaps(lf, "node", HOUR, min_gap=timedelta(hours=10))

    assert gaps.height == 1
    assert gaps["last_before"][0] == T0 + 5 * HOUR
    assert gaps["missing"][0] == timedelta(hours=24)


def test_explain_gaps_detects_plants_producing_under_another_node():
    pairs = membership(
        _detail(
            [
                ("P1", "A", 0, 1.0),
                ("P1", "A", 4, 1.0),
                ("P1", "B", 10, 1.0),  # during A's gap
                ("P1", "B", 40, 1.0),
                ("P1", "A", 60, 1.0),
            ]
        )
    )
    gap = pl.DataFrame(
        {
            "id_ons": ["A"],
            "last_before": [T0 + 2 * HOUR],
            "first_after": [T0 + 30 * HOUR],
            "missing": [timedelta(hours=27)],
        }
    )

    explained = explain_gaps(gap, pairs, entity="id_ons")

    assert explained["plants_before"][0] == 1
    assert explained["plants_elsewhere_during_gap"][0] == 1


def test_hourly_node_output_sums_plants_and_averages_half_hours():
    detail = _detail(
        [
            ("P1", "A", 0, 10.0),
            ("P2", "A", 0, 20.0),
            ("P1", "A", 1, 30.0),
            ("P2", "A", 1, 40.0),
            ("X", None, 0, 5.0),
        ]
    )

    hourly = hourly_node_output(detail).collect().sort("node")

    assert hourly["node"].to_list() == ["A", "X"]
    assert hourly["detail_mw"].to_list() == [50.0, 5.0]
    assert hourly["half_hours"].to_list() == [2, 1]


def test_alias_puts_a_node_spelled_two_ways_in_one_group():
    # The target calls the node "T"; the plant detail calls it "CJU_T", and its
    # plants later move to "B".
    detail = _detail([("P1", "CJU_T", 0, 1.0), ("P1", "B", 10, 1.0)])

    groups = stable_groups(
        membership(detail), extra_nodes=["T"], aliases={"CJU_T": "T"}
    )

    assert dict(groups.iter_rows()) == {"B": "B", "T": "B"}


def test_group_composition_counts_current_nodes_and_plants_that_joined():
    # A splits into B (P1) and C (P2); P3 is commissioned later under C.
    pairs = membership(
        _detail(
            [
                ("P1", "A", 0, 1.0),
                ("P2", "A", 0, 1.0),
                ("P1", "B", 10, 1.0),
                ("P2", "C", 10, 1.0),
                ("P3", "C", 12, 1.0),
            ]
        )
    )
    groups = stable_groups(pairs)

    early = group_composition(pairs, groups, at=T0)
    late = group_composition(pairs, groups, at=T0 + 5 * HOUR)  # step 10

    assert early.row(0, named=True) == {
        "stable_group": "A",
        "plants": 3,
        "node_ids": 3,
        "nodes_at": 1,
        "plants_joined": 1,
    }
    assert late["nodes_at"].item() == 2


def test_weighted_centre_leans_towards_the_heavier_point():
    frame = pl.DataFrame(
        {"g": ["a", "a"], "w": [3.0, 1.0], "lat": [0.0, 4.0], "lon": [10.0, 14.0]}
    )

    centre = weighted_centre(frame, "g", "w", "lat", "lon")

    assert centre.row(0) == ("a", 1.0, 11.0)


def test_turbine_centres_keep_operating_turbines_and_measure_spread():
    # Two operating 2 MW turbines 0.2° of latitude apart (about 22 km), one more
    # under construction far away; CEGs spelled the ONS and the SIGEL way.
    turbines = pl.DataFrame(
        {
            "CEG": ["EOLCVRN000001-0-01", "EOLCVRN000001-0-01", "EOLCVRN000001-0-01"],
            "OPERACAO": ["Sim", "Operação", "Construção"],
            "POT_MW": [2.0, 2.0, 2.0],
            "geometry_y": [-5.0, -5.2, -9.0],
            "geometry_x": [-36.0, -36.0, -36.0],
        }
    )
    plant_groups = pl.DataFrame(
        {"ceg_key": ["EOLCVRN000001001"], "stable_group": ["G"]}
    )

    centres = turbine_centres(turbines, plant_groups)

    row = centres.row(0, named=True)
    assert row["turbines"] == 2
    assert row["latitude"] == pytest.approx(-5.1)
    assert row["radius_km"] == pytest.approx(11.1, abs=0.1)
