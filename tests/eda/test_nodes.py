from datetime import datetime, timedelta

import polars as pl

from scripts.eda.nodes import (
    explain_gaps,
    hourly_node_output,
    long_gaps,
    membership,
    stable_groups,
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
