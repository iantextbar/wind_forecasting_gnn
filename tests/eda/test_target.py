from datetime import datetime, timedelta

import polars as pl

from scripts.eda.target import (
    constant_runs,
    held_at_limit,
    hourly_limits,
    hourly_wind,
    zero_output_cause,
)

HOUR = timedelta(hours=1)
HALF = timedelta(minutes=30)
T0 = datetime(2023, 1, 1)


def test_constant_runs_break_on_value_entity_and_missing_steps():
    lf = pl.LazyFrame(
        {
            "id": ["a"] * 6 + ["b"],
            "din_instante": [T0 + h * HOUR for h in (0, 1, 2, 3, 5, 6)]
            + [T0 + 7 * HOUR],
            "v": [0.0, 0.0, 5.0, 5.0, 5.0, 5.0, 5.0],
        }
    )

    runs = constant_runs(lf, "id", "v", HOUR).collect()

    # a: 0,0 | 5,5 | (gap) 5,5 ; b: 5
    assert runs.select("id", "value", "hours").rows() == [
        ("a", 0.0, 2),
        ("a", 5.0, 2),
        ("a", 5.0, 2),
        ("b", 5.0, 1),
    ]


def test_constant_runs_treat_nulls_as_their_own_value():
    lf = pl.LazyFrame(
        {
            "id": ["a"] * 3,
            "din_instante": [T0 + h * HOUR for h in range(3)],
            "v": [None, None, 1.0],
        }
    )

    runs = constant_runs(lf, "id", "v", HOUR).collect()

    assert runs["hours"].to_list() == [2, 1]


def test_hourly_limits_combine_the_two_half_hours():
    lf = pl.LazyFrame(
        {
            "id_ons": ["n"] * 4,
            "din_instante": [T0, T0 + HALF, T0 + HOUR, T0 + HOUR + HALF],
            "val_geracaolimitada": [10.0, 20.0, None, 0.0],
        }
    )

    hours = hourly_limits(lf).collect().sort("din_instante")

    assert hours["limited_any"].to_list() == [True, True]
    assert hours["limited_all"].to_list() == [True, False]
    assert hours["limit_mw"].to_list() == [15.0, 0.0]


def test_hourly_wind_uses_valid_plausible_readings_of_the_published_node():
    lf = pl.LazyFrame(
        {
            "id_ons": ["P1", "P2", "P3", "X"],
            "id_ons_conjuntousina": ["A", "A", "A", None],
            "din_instante": [T0, T0 + HALF, T0, T0],
            "val_ventoverificado": [4.0, 6.0, 900.0, 2.0],
            "flg_dadoventoinvalido": [0, 0, 0, 0],
        },
        schema_overrides={"id_ons_conjuntousina": pl.String},
    )

    wind = hourly_wind(lf).collect().sort("node")

    assert wind.select("node", "wind_ms", "readings").rows() == [
        ("A", 5.0, 2),
        ("X", 2.0, 1),
    ]


def test_zero_output_cause_puts_an_order_to_stop_first():
    frame = pl.DataFrame(
        {
            "limited_any": [True, False, False, True, False, None],
            "limit_mw": [0.0, None, None, 30.0, None, None],
            "wind_ms": [9.0, 1.5, 8.0, 8.0, None, 2.0],
        }
    )

    causes = frame.select(zero_output_cause().alias("c"))["c"].to_list()

    assert causes == [
        "ordered to zero",
        "calm",
        "wind present, no limit",
        "limited above zero, wind present",
        "no wind reading",
        "calm",
    ]


def test_held_at_limit_needs_both_half_hours_limited_and_output_at_the_limit():
    frame = pl.DataFrame(
        {
            "value": [17.0, 17.0, 17.0, 17.0],
            "limited_all": [True, True, False, None],
            "limit_mw": [17.2, 25.0, 17.0, None],
        }
    )

    assert frame.select(held_at_limit())["held_at_limit"].to_list() == [
        True,
        False,
        False,
        False,
    ]
