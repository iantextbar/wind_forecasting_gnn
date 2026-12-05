from datetime import datetime, timedelta

import polars as pl
import pytest

from scripts.eda.curtailment import (
    bias_correction_check,
    error_summary,
    node_wind_validity,
    reference_errors,
)

T0 = datetime(2023, 1, 1)
HALF_HOUR = timedelta(minutes=30)


def _detail() -> pl.LazyFrame:
    # Node A: P1 valid, P2 invalid at T0; both valid at T0 + 30 min.
    # Standalone plant X: null flag.
    return pl.LazyFrame(
        {
            "id_ons": ["P1", "P2", "P1", "P2", "X"],
            "id_ons_conjuntousina": ["A", "A", "A", "A", None],
            "din_instante": [T0, T0, T0 + HALF_HOUR, T0 + HALF_HOUR, T0],
            "flg_dadoventoinvalido": [0, 1, 0, 0, None],
            "val_geracaoestimada": [10.0, 20.0, 15.0, 15.0, 5.0],
            "val_geracaoverificada": [9.0, 21.0, 14.0, 16.0, 5.0],
        },
        schema_overrides={"id_ons_conjuntousina": pl.String},
    )


def test_node_wind_validity_requires_every_plant_valid():
    validity = node_wind_validity(_detail()).collect().sort("node", "din_instante")

    assert validity["all_wind_valid"].to_list() == [False, True, False]
    assert validity["plants_valid"].to_list() == [1, 2, 0]
    assert validity["plant_estimate_mw"].to_list() == [30.0, 30.0, 5.0]


def test_reference_errors_flags_limits_and_compares_plant_estimate_on_matching_rows():
    nodes = pl.LazyFrame(
        {
            "id_ons": ["A", "A", "X", "Y"],
            "din_instante": [T0, T0 + HALF_HOUR, T0, T0],
            "val_geracao": [30.0, 30.0, 50.0, 1.0],
            "val_geracaolimitada": [None, 25.0, None, None],
            "val_geracaoreferencia": [28.0, 40.0, 50.0, None],
        },
        schema_overrides={"val_geracaolimitada": pl.Float64},
    )

    errors = (
        reference_errors(nodes, node_wind_validity(_detail()))
        .collect()
        .sort("id_ons", "din_instante")
    )

    # Y has no estimate and is dropped.
    assert errors["id_ons"].to_list() == ["A", "A", "X"]
    assert errors["limited"].to_list() == [False, True, False]
    assert errors["error_mw"].to_list() == [-2.0, 10.0, 0.0]
    # X's plant output (5 MW) does not match its node output (50 MW).
    assert errors["plant_estimate_error_mw"].to_list() == [0.0, 0.0, None]


def test_error_summary_reports_bias_and_mae():
    errors = pl.DataFrame(
        {
            "k": ["a", "a"],
            "output_mw": [10.0, 20.0],
            "reference_mw": [12.0, 16.0],
            "error_mw": [2.0, -4.0],
        }
    )

    row = error_summary(errors, "k").row(0, named=True)

    assert row["bias_mw"] == -1.0
    assert row["mae_mw"] == 3.0
    assert row["reference_below_output"] == 0.5


def test_bias_correction_is_fitted_on_one_frame_and_scored_on_the_other():
    fit = pl.DataFrame({"id_ons": ["A", "A", "B"], "error_mw": [-10.0, -10.0, 4.0]})
    score = pl.DataFrame({"id_ons": ["A", "C"], "error_mw": [-8.0, 3.0]})

    result = bias_correction_check(fit, score, "id_ons")

    # A is corrected by +10 (to 2); C has no correction.
    assert result["mae_raw_mw"] == pytest.approx(5.5)
    assert result["mae_corrected_mw"] == pytest.approx(2.5)
