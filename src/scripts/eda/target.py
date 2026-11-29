"""Quality checks of the hourly target (generation and capacity per ONS node).

Suspect values are classified with evidence from the curtailment table (was output
limited, and to what?) and from the plants' measured wind (was there wind to
produce from?). Bronze keeps every value; silver decides what to mask (D-028).
"""

from __future__ import annotations

from datetime import timedelta

import polars as pl

from scripts.eda.nodes import CONJUNTO, NODE, PLANT, node_of

TIME = "din_instante"

# Typical cut-in speed of modern wind turbines (3–4 m/s): below it a turbine does
# not produce. Taken from manufacturers' specifications, not from this data
# (SIGEL has no cut-in speed); measured hub wind below it explains zero output.
CUT_IN_MS = 3.0
# Hourly mean wind above this does not occur at Brazilian wind sites; the plant
# detail holds readings up to 1,082 m/s, which are sensor errors.
MAX_PLAUSIBLE_WIND_MS = 40.0
# Output within this many MW of the limit counts as held at the limit: hourly
# means of half-hourly values, published with three decimals or as whole MW.
AT_LIMIT_TOLERANCE_MW = 0.5


def constant_runs(
    lf: pl.LazyFrame, entity: str, value: str, step: timedelta
) -> pl.LazyFrame:
    """Runs of identical consecutive values on each entity's regular grid.

    A run breaks when the value changes, the entity changes, or a step is
    missing. Null values form their own runs.

    Returns columns: entity, ``run`` (id), ``start``, ``end``, ``value``,
    ``hours`` (steps in the run).
    """
    ordered = lf.select(entity, TIME, value).sort(entity, TIME)
    breaks = (
        (pl.col(value).ne_missing(pl.col(value).shift()))
        | (pl.col(entity) != pl.col(entity).shift())
        | ((pl.col(TIME) - pl.col(TIME).shift()) != step)
    ).fill_null(True)

    return (
        ordered.with_columns(breaks.cum_sum().alias("run"))
        .group_by("run")
        .agg(
            pl.col(entity).first(),
            pl.col(TIME).min().alias("start"),
            pl.col(TIME).max().alias("end"),
            pl.col(value).first().alias("value"),
            pl.len().alias("hours"),
        )
        .sort(entity, "start")
    )


def hourly_limits(nodes: pl.LazyFrame) -> pl.LazyFrame:
    """Curtailment per ONS node and hour, from the half-hourly curtailment table.

    Columns: ``node``, ``din_instante`` (hour, interval start), ``limited_any``,
    ``limited_all`` (both half-hours limited), ``limit_mw`` (mean of the
    half-hours' limits, MW; null when none was limited).
    """
    limited = pl.col("val_geracaolimitada").is_not_null()

    return nodes.group_by(
        pl.col("id_ons").alias(NODE), pl.col(TIME).dt.truncate("1h")
    ).agg(
        limited.any().alias("limited_any"),
        (limited.all() & (pl.len() == 2)).alias("limited_all"),
        pl.col("val_geracaolimitada").mean().alias("limit_mw"),
    )


def hourly_wind(detail: pl.LazyFrame, every: str = "1h") -> pl.LazyFrame:
    """Mean measured wind of each ONS node's plants per period (m/s).

    ``every`` is the averaging period (a Polars duration, ``"1h"`` or ``"30m"``);
    labels are the period's start, like ONS's own (D-030). Only readings marked
    valid and below :data:`MAX_PLAUSIBLE_WIND_MS` count.
    Columns: ``node``, ``din_instante`` (period start), ``wind_ms``, ``readings``.
    """
    valid = (pl.col("flg_dadoventoinvalido") == 0) & (
        pl.col("val_ventoverificado") <= MAX_PLAUSIBLE_WIND_MS
    )

    return (
        detail.filter(valid)
        .with_columns(node_of(pl.col(PLANT), pl.col(CONJUNTO)).alias(NODE))
        .group_by(NODE, pl.col(TIME).dt.truncate(every))
        .agg(
            pl.col("val_ventoverificado").mean().alias("wind_ms"),
            pl.len().alias("readings"),
        )
    )


def zero_output_cause(cut_in_ms: float = CUT_IN_MS) -> pl.Expr:
    """Most likely cause of a zero-output hour, from limit and wind columns.

    Expects ``limited_any``, ``limit_mw`` and ``wind_ms`` (nulls where the tables
    have no row). Order matters: an order to stop explains zero output whatever
    the wind.
    """
    return (
        pl.when(pl.col("limited_any") & (pl.col("limit_mw") == 0))
        .then(pl.lit("ordered to zero"))
        .when(pl.col("wind_ms").is_null())
        .then(pl.lit("no wind reading"))
        .when(pl.col("wind_ms") < cut_in_ms)
        .then(pl.lit("calm"))
        .when(pl.col("limited_any"))
        .then(pl.lit("limited above zero, wind present"))
        .otherwise(pl.lit("wind present, no limit"))
    )


def held_at_limit(tolerance_mw: float = AT_LIMIT_TOLERANCE_MW) -> pl.Expr:
    """True where an hour's output equals its curtailment limit.

    Expects ``value`` (output, MW), ``limited_all`` and ``limit_mw``. Output pinned
    to a limit stays flat because of the operator, not because a sensor stuck.
    """
    at_limit = (pl.col("value") - pl.col("limit_mw")).abs() <= tolerance_mw

    return (pl.col("limited_all").fill_null(False) & at_limit.fill_null(False)).alias(
        "held_at_limit"
    )
