"""ONS's estimate of unconstrained output as a stand-in target on curtailed steps.

``val_geracaoreferencia`` (curtailment table, per ONS node and half-hour, MW) is what
ONS estimates a node would have produced without a limit: each plant's
wind-to-power curve applied to its measured wind (RO-AO.BR.13 Rev. 09, items 4.10
and 5.2.2.2). A plant whose wind or availability data failed is left out of its
conjunto's sum (item 5.2.2.5), so the estimate then covers only part of the node.
It can be checked against measured output only on half-hours without a limit.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta

import polars as pl

from scripts.eda.bronze import scan
from scripts.eda.nodes import CONJUNTO, NODE, PLANT, month_starts, node_of
from scripts.utils.paths import DataPaths

TIME = "din_instante"
NODES = "constrained_off_eolica_usina_conjunto"
DETAIL = "constrained_off_eolica_detalhamento_usina"

OUTPUT, LIMIT, REFERENCE = "val_geracao", "val_geracaolimitada", "val_geracaoreferencia"
PLANT_ESTIMATE = "val_geracaoestimada"

# The plant detail and the node table measure output separately and disagree on
# some node-hours (``02`` §5). The plant-level estimate is compared with the node's
# only where the plants' output matches the node's within this tolerance, so a
# difference between the estimates is not a difference between the tables.
DETAIL_MATCH_SHARE = 0.02
DETAIL_MATCH_MW = 1.0


def node_wind_validity(detail: pl.LazyFrame) -> pl.LazyFrame:
    """Per ONS node and half-hour: how many plants have valid measured wind.

    Valid means ``flg_dadoventoinvalido == 0``, ONS's own flag (a null flag counts
    as invalid). Columns: ``node``, ``din_instante``, ``plants``, ``plants_valid``,
    ``all_wind_valid``, ``plant_estimate_mw`` (sum of ``val_geracaoestimada``, MW),
    ``plant_estimate_nulls``, ``plant_output_mw`` (sum of measured output, MW).
    """
    valid = (pl.col("flg_dadoventoinvalido") == 0).fill_null(False)

    return (
        detail.with_columns(node_of(pl.col(PLANT), pl.col(CONJUNTO)).alias(NODE))
        .group_by(NODE, TIME)
        .agg(
            pl.len().alias("plants"),
            valid.sum().alias("plants_valid"),
            pl.col(PLANT_ESTIMATE).sum().alias("plant_estimate_mw"),
            pl.col(PLANT_ESTIMATE).null_count().alias("plant_estimate_nulls"),
            pl.col("val_geracaoverificada").sum().alias("plant_output_mw"),
        )
        .with_columns(
            (pl.col("plants_valid") == pl.col("plants")).alias("all_wind_valid")
        )
    )


def reference_errors(nodes: pl.LazyFrame, validity: pl.LazyFrame) -> pl.LazyFrame:
    """The node estimate's error against measured output, per node and half-hour.

    Args:
        nodes: curtailment table rows (``id_ons``, ``din_instante``,
            ``val_geracao``, ``val_geracaolimitada``, ``val_geracaoreferencia``).
        validity: output of :func:`node_wind_validity`.

    Returns:
        Columns ``id_ons``, ``din_instante``, ``limited``, ``all_wind_valid``
        (false when the node has no plant detail), ``output_mw``,
        ``reference_mw``, ``error_mw`` (estimate − output) and
        ``plant_estimate_error_mw`` (summed plant estimates − output, only where
        the plant detail matches the node's output, see
        :data:`DETAIL_MATCH_SHARE`). Rows without output or estimate are dropped.
    """
    output = pl.col(OUTPUT)
    matches = (pl.col("plant_estimate_nulls") == 0) & (
        (pl.col("plant_output_mw") - output).abs()
        <= DETAIL_MATCH_SHARE * output.abs() + DETAIL_MATCH_MW
    )

    return (
        nodes.drop_nulls([OUTPUT, REFERENCE])
        .join(validity, left_on=["id_ons", TIME], right_on=[NODE, TIME], how="left")
        .select(
            "id_ons",
            TIME,
            pl.col(LIMIT).is_not_null().alias("limited"),
            pl.col("all_wind_valid").fill_null(False),
            output.alias("output_mw"),
            pl.col(REFERENCE).alias("reference_mw"),
            (pl.col(REFERENCE) - output).alias("error_mw"),
            pl.when(matches)
            .then(pl.col("plant_estimate_mw") - output)
            .alias("plant_estimate_error_mw"),
        )
    )


def error_summary(errors: pl.DataFrame, by: str | Sequence[str]) -> pl.DataFrame:
    """Bias and mean absolute error of the estimate (MW) per group of rows.

    Columns: the ``by`` keys, ``half_hours``, ``output_mw`` and ``reference_mw``
    (means), ``bias_mw``, ``mae_mw`` and ``reference_below_output`` (share).
    """
    return (
        errors.group_by(by)
        .agg(
            pl.len().alias("half_hours"),
            pl.col("output_mw").mean(),
            pl.col("reference_mw").mean(),
            pl.col("error_mw").mean().alias("bias_mw"),
            pl.col("error_mw").abs().mean().alias("mae_mw"),
            (pl.col("error_mw") < 0).mean().alias("reference_below_output"),
        )
        .sort(by)
    )


def bias_correction_check(
    fit: pl.DataFrame, score: pl.DataFrame, keys: str | Sequence[str]
) -> dict[str, float]:
    """Whether subtracting a mean error fitted on ``fit`` improves ``score``.

    The correction is the mean ``error_mw`` per ``keys`` (e.g. node, or node and
    hour) in ``fit``; keys unseen in ``fit`` get none. Both frames are rows of
    :func:`reference_errors`. Returns the mean absolute error and bias on ``score``
    before and after, MW.
    """
    correction = fit.group_by(keys).agg(pl.col("error_mw").mean().alias("correction"))
    corrected = score.join(correction, on=keys, how="left").with_columns(
        (pl.col("error_mw") - pl.col("correction").fill_null(0)).alias("corrected")
    )

    return {
        "mae_raw_mw": corrected["error_mw"].abs().mean(),
        "mae_corrected_mw": corrected["corrected"].abs().mean(),
        "bias_raw_mw": corrected["error_mw"].mean(),
        "bias_corrected_mw": corrected["corrected"].mean(),
    }


def reference_errors_by_month(
    paths: DataPaths, start: datetime, end: datetime
) -> pl.DataFrame:
    """:func:`reference_errors` for ``[start, end)`` (ONS time), month by month.

    The plant detail is too large to group at once on the local machine. Floats are
    stored as 32-bit to bound memory.
    """
    nodes = scan(paths, NODES, [TIME, "id_ons", OUTPUT, LIMIT, REFERENCE])
    detail = scan(
        paths,
        DETAIL,
        [
            TIME,
            PLANT,
            CONJUNTO,
            "flg_dadoventoinvalido",
            PLANT_ESTIMATE,
            "val_geracaoverificada",
        ],
    )

    parts = []
    for month in month_starts(start, end - timedelta(minutes=30)):
        month_end = min((month + timedelta(days=32)).replace(day=1), end)
        window = pl.col(TIME).is_between(month, month_end, closed="left")
        parts.append(
            reference_errors(
                nodes.filter(window), node_wind_validity(detail.filter(window))
            )
            .with_columns(pl.col(pl.Float64).cast(pl.Float32))
            .collect(engine="streaming")
        )

    return pl.concat(parts)
