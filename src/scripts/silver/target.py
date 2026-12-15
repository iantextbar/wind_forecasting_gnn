"""The target and the past-output inputs: clean per ONS node, then sum per group.

Three tables, in order:
- ``ons_node_halfhour``: curtailment and measured wind per ONS node and half-hour,
  from the curtailment table and the plant detail.
- ``ons_node_hour``: the target table per ONS node and hour, on a complete hourly
  grid within the node's span, with each D-032 rule as a flag and the D-022 training
  value. Rules are applied here, before grouping (D-032).
- ``node_hour``: per stable group and hour (D-007), the model's node inputs and
  targets. A value is null where it may not be used; there are no separate masks.

Leakage (D-038): a rule that looks ahead (a stuck run's later hours, all later
capacity) may remove a *target* but not an *input*: inputs use the causal form of
each rule, computable from data up to the hour itself.
"""

from __future__ import annotations

import logging

import polars as pl

from scripts.silver.build import Built, Reader
from scripts.silver.config import SilverConfig
from scripts.silver.nodes import (
    CONJUNTO,
    DETAIL,
    GROUP,
    NODE,
    ONS_TIME,
    PLANT,
    node_of,
    target_rows,
)
from scripts.silver.schemas import SHARE_TOLERANCE
from scripts.silver.time import (
    HALF_HOUR,
    HOUR,
    TIME,
    Window,
    hour_grid,
    month_windows,
    ons_bounds,
    ons_interval_end,
)

logger = logging.getLogger(__name__)

CURTAILMENT = "constrained_off_eolica_usina_conjunto"
GEN, CAP = "val_geracaoverificada", "val_capacidadeinstalada"
# Every limited half-hour carries one of these ``cod_razaorestricao`` codes:
# reliability, oversupply of energy, and external (D-018). The schemas check that the
# columns per reason add up to the total, so a new code stops the build.
LIMIT_REASONS = ("CNF", "ENE", "REL")
HALFHOURS_BY_REASON = {r: f"limited_halfhours_{r.lower()}" for r in LIMIT_REASONS}
SHARE_BY_REASON = {r: f"limited_share_{r.lower()}" for r in LIMIT_REASONS}

# Batch of ONS nodes per part of ``ons_node_hour``: whole series of ~20 nodes (about
# 0.9M node-hours) keep the build well under the 2.2 GB cap; all 204 at once do not.
NODES_PER_PART = 20

# Zero output is explained by an order to stop or a calm; these causes are not.
UNEXPLAINED_ZERO = ("wind present, no limit", "no wind reading")


def zero_output_cause(cut_in_ms: float = SilverConfig.cut_in_ms) -> pl.Expr:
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


def held_at_limit(
    tolerance_mw: float = SilverConfig.at_limit_tolerance_mw, value: str = "value"
) -> pl.Expr:
    """True where an hour's output equals its curtailment limit.

    Expects ``value`` (output, MW), ``limited_all`` and ``limit_mw``. Output pinned
    to a limit stays flat because of the operator, not because a sensor stuck.
    """
    at_limit = (pl.col(value) - pl.col("limit_mw")).abs() <= tolerance_mw

    return (pl.col("limited_all").fill_null(False) & at_limit.fill_null(False)).alias(
        "held_at_limit"
    )


# --- ons_node_halfhour --------------------------------------------------------


def half_hour_months(shared: None, config: SilverConfig) -> list[Window]:
    """Parts of ``ons_node_halfhour``: UTC months of half-hour labels."""
    return month_windows(config, HALF_HOUR)


def valid_wind_reading(config: SilverConfig) -> pl.Expr:
    """A plant-detail wind reading (m/s) that may be used: ONS's validity flag says
    valid (``flg_dadoventoinvalido == 0``) and the value is physically plausible."""
    valid_flag = (pl.col("flg_dadoventoinvalido") == 0).fill_null(False)
    return valid_flag & (pl.col("val_ventoverificado") <= config.max_plausible_wind_ms)


def in_faulty_wind_span(config: SilverConfig) -> pl.Expr:
    """Plant-detail rows in a plant-month whose anemometer is faulty (D-032).

    Kept apart from :func:`valid_wind_reading`, which ``11_plant_wind_check`` uses to
    detect the faults: excluding them there would hide them from the check.
    """
    month = pl.col(ONS_TIME).dt.truncate("1mo").dt.date()
    spans = [
        (pl.col(PLANT) == plant) & month.is_between(first, last)
        for plant, first, last in config.faulty_wind_spans
    ]
    return pl.any_horizontal(pl.lit(False), *spans).fill_null(False)


def build_ons_node_halfhour(
    window: Window, shared: None, reader: Reader, config: SilverConfig
) -> Built:
    """``ons_node_halfhour`` for one month: curtailment and wind per ONS node.

    One row per (``node``, ``time``) present in either table. Columns:
    ``limited`` (true / false; **null when the curtailment table has no record**,
    i.e. unknown, D-038), ``limit_mw``, ``reference_mw`` (ONS's estimate of
    unconstrained output), ``output_mw`` (measured output, curtailment table),
    ``reason`` (``cod_razaorestricao``), ``plants`` and ``plants_valid_wind``
    (plants of the node in the plant detail, and those with
    ``flg_dadoventoinvalido == 0``), ``wind_sum_ms`` and ``wind_readings`` (sum
    and count of valid readings up to ``max_plausible_wind_ms``). A plant in one of
    its ``faulty_wind_spans`` counts in ``plants`` only (D-032). All MW are means
    over the half-hour.
    """
    start, end = ons_bounds(window, HALF_HOUR)
    in_window = pl.col(ONS_TIME).is_between(start, end, closed="left")
    aliases = dict(config.node_aliases)

    curtailment = (
        reader.bronze(
            CURTAILMENT,
            [
                PLANT,
                ONS_TIME,
                "val_geracao",
                "val_geracaolimitada",
                "val_geracaoreferencia",
                "cod_razaorestricao",
            ],
        )
        .filter(in_window)
        .select(
            pl.col(PLANT).replace(aliases).alias(NODE),
            ons_interval_end(ONS_TIME, HALF_HOUR).alias(TIME),
            pl.col("val_geracaolimitada").is_not_null().alias("limited"),
            pl.col("val_geracaolimitada").alias("limit_mw"),
            pl.col("val_geracaoreferencia").alias("reference_mw"),
            pl.col("val_geracao").alias("output_mw"),
            pl.col("cod_razaorestricao").alias("reason"),
        )
    )

    faulty = in_faulty_wind_span(config)
    flagged_valid = (pl.col("flg_dadoventoinvalido") == 0).fill_null(False)
    valid_flag = flagged_valid & ~faulty
    wind_ok = valid_wind_reading(config) & ~faulty
    wind = (
        reader.bronze(
            DETAIL,
            [PLANT, CONJUNTO, ONS_TIME, "val_ventoverificado", "flg_dadoventoinvalido"],
        )
        .filter(in_window)
        .with_columns(
            node_of(pl.col(PLANT), pl.col(CONJUNTO)).replace(aliases).alias(NODE),
            ons_interval_end(ONS_TIME, HALF_HOUR).alias(TIME),
        )
        .group_by(NODE, TIME)
        .agg(
            pl.len().cast(pl.UInt32).alias("plants"),
            valid_flag.sum().cast(pl.UInt32).alias("plants_valid_wind"),
            pl.col("val_ventoverificado").filter(wind_ok).sum().alias("wind_sum_ms"),
            wind_ok.sum().cast(pl.UInt32).alias("wind_readings"),
            (valid_wind_reading(config) & faulty).sum().alias("faulty_readings"),
        )
    )

    frame = (
        curtailment.join(wind, on=[NODE, TIME], how="full", coalesce=True)
        .with_columns(
            pl.col("plants", "plants_valid_wind", "wind_readings").fill_null(0),
            pl.col("wind_sum_ms").fill_null(0.0),
        )
        .collect(engine="streaming")
    )

    counts = {
        "half_hours": frame.height,
        "half_hours_without_curtailment_record": frame["limited"].null_count(),
        "half_hours_limited": int(frame["limited"].sum()),
        "wind_readings_dropped_as_faulty": int(frame["faulty_readings"].sum()),
    }
    return Built(frame.drop("faulty_readings"), counts)


# --- ons_node_hour --------------------------------------------------------------


def target_nodes(reader: Reader, config: SilverConfig) -> pl.DataFrame:
    """Span of every target node (``node``, ``first_time``, ``last_time``)."""
    return (
        reader.silver("node_members", [NODE, "in_target", "first_time", "last_time"])
        .filter(pl.col("in_target"))
        .drop("in_target")
        .sort(NODE)
        .collect()
    )


def node_batches(spans: pl.DataFrame, config: SilverConfig) -> list[pl.DataFrame]:
    """Spans cut into batches of :data:`NODES_PER_PART` nodes, in node order."""
    return [
        spans.slice(offset, NODES_PER_PART)
        for offset in range(0, spans.height, NODES_PER_PART)
    ]


def build_ons_node_hour(
    batch: pl.DataFrame, shared: pl.DataFrame, reader: Reader, config: SilverConfig
) -> Built:
    """``ons_node_hour`` for a batch of ONS nodes: the target, flagged per D-032.

    One row per node and hour from its first to its last target hour (its span),
    so a missing hour is a row with ``row_present`` false and the node's capacity
    carried into it. Columns (MW are hourly means):

    - ``generation_mw``: published output, negative values set to 0 (D-032);
      null where the row is missing.
    - ``capacity_mw``: installed capacity, the last published value carried
      forward (past only, D-032); null before the first one.
    - ``curtailment_known``: both half-hours have a curtailment record.
    - ``limited_halfhours``: 0–2; null when unknown. ``limited_halfhours_cnf``,
      ``_ene`` and ``_rel`` split it by the limit's reason (:data:`LIMIT_REASONS`).
    - ``limit_mw``: mean limit over the limited half-hours.
    - ``wind_ms``: mean valid measured wind of the node's plants.
    - ``train_generation_mw``: the D-022 training value. Unlimited hours keep
      ``generation_mw``. Limited hours take the larger of ``generation_mw`` and
      the half-hours' mean, where each limited half-hour contributes ONS's
      estimate and the other its measured output. Null if a limited half-hour
      lacks valid wind at some plant, or if curtailment is unknown.
    - flags: ``zero_without_cause``, ``stuck_value`` and ``above_capacity`` (D-032
      as decided, may look ahead), their causal forms ``stuck_value_causal`` and
      ``above_capacity_causal``, and ``capacity_missing``.
    - ``target_valid``: present, and no D-032 flag. ``input_valid``: present, and
      no causal flag.
    """
    nodes = batch[NODE].to_list()
    grid = (
        batch.select(
            NODE,
            pl.datetime_ranges(
                "first_time", "last_time", HOUR, time_unit="us", time_zone="UTC"
            ).alias(TIME),
        )
        .explode(TIME)
        .lazy()
    )
    published = (
        target_rows(reader, config, [PLANT, GEN, CAP])
        .filter(pl.col(PLANT).is_in(nodes))
        .select(
            pl.col(PLANT).alias(NODE),
            ons_interval_end(ONS_TIME, HOUR).alias(TIME),
            pl.col(GEN).alias("raw_mw"),
            pl.col(CAP).alias("raw_capacity_mw"),
            pl.lit(True).alias("row_present"),
        )
    )
    curtailment = _hourly_curtailment(reader, nodes)

    frame = (
        grid.join(published, on=[NODE, TIME], how="left")
        .join(curtailment, on=[NODE, TIME], how="left")
        .sort(NODE, TIME)
        .with_columns(
            pl.col("row_present").fill_null(False),
            pl.col("raw_capacity_mw").forward_fill().over(NODE).alias("capacity_mw"),
            pl.col("records").fill_null(0),
        )
        .with_columns(_curtailment_state())
        .with_columns(_rule_flags(config))
        .with_columns(_derived_columns())
        .collect()
    )

    counts = _ons_node_hour_counts(frame)
    return Built(frame.select(ONS_NODE_HOUR_COLUMNS), counts)


ONS_NODE_HOUR_COLUMNS = [
    NODE,
    TIME,
    "row_present",
    "generation_mw",
    "capacity_mw",
    "curtailment_known",
    "limited_halfhours",
    *HALFHOURS_BY_REASON.values(),
    "limit_mw",
    "wind_ms",
    "train_generation_mw",
    "zero_without_cause",
    "stuck_value",
    "stuck_value_causal",
    "above_capacity",
    "above_capacity_causal",
    "capacity_missing",
    "target_valid",
    "input_valid",
]


def _hourly_curtailment(reader: Reader, nodes: list[str]) -> pl.LazyFrame:
    """Half-hours of ``ons_node_halfhour`` gathered into the hour that holds them.

    The hour labelled t holds the half-hours labelled t − 30 min and t.
    """
    limited = pl.col("limited")
    wind_valid = (pl.col("plants") > 0) & (
        pl.col("plants_valid_wind") == pl.col("plants")
    )
    # Per half-hour: ONS's estimate if limited (D-022), measured output otherwise.
    value = pl.when(limited).then(pl.col("reference_mw")).otherwise(pl.col("output_mw"))
    usable = (~limited | (wind_valid & pl.col("reference_mw").is_not_null())) & (
        value.is_not_null()
    )

    return (
        reader.silver(
            "ons_node_halfhour",
            [
                NODE,
                TIME,
                "limited",
                "reason",
                "limit_mw",
                "reference_mw",
                "output_mw",
                "plants",
                "plants_valid_wind",
                "wind_sum_ms",
                "wind_readings",
            ],
        )
        .filter(pl.col(NODE).is_in(nodes))
        .with_columns(
            ((pl.col(TIME) - HALF_HOUR).dt.truncate("1h") + HOUR).alias("hour")
        )
        .group_by(NODE, "hour")
        .agg(
            limited.is_not_null().sum().alias("records"),
            limited.sum().cast(pl.UInt8).alias("limited_halfhours"),
            *(
                (limited & (pl.col("reason") == reason))
                .sum()
                .cast(pl.UInt8)
                .alias(column)
                for reason, column in HALFHOURS_BY_REASON.items()
            ),
            pl.col("limit_mw").filter(limited).mean().alias("limit_mw"),
            value.mean().alias("estimate_mw"),
            usable.filter(limited.is_not_null()).all().alias("estimate_usable"),
            # Null, not 0/0 = NaN, where no plant had a valid reading.
            _ratio(pl.col("wind_sum_ms").sum(), pl.col("wind_readings").sum()).alias(
                "wind_ms"
            ),
        )
        .rename({"hour": TIME})
    )


def _curtailment_state() -> list[pl.Expr]:
    """``curtailment_known``, and ``limited_any`` / ``limited_all`` (null if not)."""
    known = pl.col("records") == 2
    return [
        known.alias("curtailment_known"),
        pl.when(known).then(pl.col("limited_halfhours") > 0).alias("limited_any"),
        pl.when(known).then(pl.col("limited_halfhours") == 2).alias("limited_all"),
    ]


def _rule_flags(config: SilverConfig) -> list[pl.Expr]:
    """D-032's rules as flags, each in its decided form and, if that looks ahead,
    in its causal form. Rules see the raw published output (negative included).

    Unknown curtailment reads as no limit, as in the EDA that fixed D-032's numbers
    (D-038): :func:`zero_output_cause` treats a null ``limited_any`` as false.
    """
    value = pl.col("raw_mw")
    present = value.is_not_null()
    slack = 1 + config.capacity_slack

    # Runs of one exact value on the node's hourly grid; a missing hour is a null
    # value and so breaks the run.
    breaks = (
        value.ne_missing(value.shift()) | (pl.col(NODE) != pl.col(NODE).shift())
    ).fill_null(True)
    run = breaks.cum_sum()
    held = held_at_limit(config.at_limit_tolerance_mw, "raw_mw")
    run_pos = pl.int_range(1, pl.len() + 1).over(run)
    # Causal: every hour of the run so far was held at the limit.
    held_so_far = held.cast(pl.Int32).cum_sum().over(run) == run_pos
    at_rated = (
        value >= config.rated_share * pl.col("raw_capacity_mw").first().over(run)
    ).fill_null(False)
    flat = present & (value != 0)
    later_capacity = pl.col("raw_capacity_mw").cum_max(reverse=True).over(NODE)
    unexplained_zero = zero_output_cause(config.cut_in_ms).is_in(UNEXPLAINED_ZERO)

    return [
        (present & (value == 0) & unexplained_zero).alias("zero_without_cause"),
        (
            flat
            & (pl.len().over(run) >= config.stuck_min_hours)
            & ~(held.all().over(run) | at_rated)
        ).alias("stuck_value"),
        (flat & (run_pos >= config.stuck_min_hours) & ~(held_so_far | at_rated)).alias(
            "stuck_value_causal"
        ),
        ((value > slack * pl.col("raw_capacity_mw")) & (value > slack * later_capacity))
        .fill_null(False)
        .alias("above_capacity"),
        (value > slack * pl.col("capacity_mw"))
        .fill_null(False)
        .alias("above_capacity_causal"),
        (present & pl.col("capacity_mw").is_null()).alias("capacity_missing"),
    ]


def _derived_columns() -> list[pl.Expr]:
    present = pl.col("raw_mw").is_not_null()
    flags = (
        pl.col("zero_without_cause")
        | pl.col("above_capacity")
        | pl.col("capacity_missing")
    )
    generation = pl.col("raw_mw").clip(lower_bound=0)
    substituted = pl.max_horizontal(generation, pl.col("estimate_mw"))

    return [
        generation.alias("generation_mw"),
        *(
            pl.when(pl.col("curtailment_known")).then(pl.col(column)).alias(column)
            for column in ("limited_halfhours", *HALFHOURS_BY_REASON.values())
        ),
        pl.when(~pl.col("curtailment_known"))
        .then(None)
        .when(pl.col("limited_halfhours") == 0)
        .then(generation)
        .when(pl.col("estimate_usable"))
        .then(substituted)
        .alias("train_generation_mw"),
        (present & ~(flags | pl.col("stuck_value"))).alias("target_valid"),
        (
            present
            & ~(
                pl.col("zero_without_cause")
                | pl.col("stuck_value_causal")
                | pl.col("above_capacity_causal")
                | pl.col("capacity_missing")
            )
        ).alias("input_valid"),
    ]


def _ons_node_hour_counts(frame: pl.DataFrame) -> dict[str, int]:
    present = frame.filter(pl.col("row_present"))
    flags = [
        "zero_without_cause",
        "stuck_value",
        "stuck_value_causal",
        "above_capacity",
        "above_capacity_causal",
        "capacity_missing",
    ]
    limited = present.filter(pl.col("limited_halfhours") > 0)

    return {
        "node_hours": frame.height,
        "missing_rows": frame.height - present.height,
        "negative_output_set_to_zero": int((present["raw_mw"] < 0).sum()),
        **{f"flag_{f}": int(present[f].sum()) for f in flags},
        "target_invalid": int((~present["target_valid"]).sum()),
        "input_invalid": int((~present["input_valid"]).sum()),
        "curtailment_unknown": int((~present["curtailment_known"]).sum()),
        "limited_hours": limited.height,
        "limited_hours_without_training_value": limited[
            "train_generation_mw"
        ].null_count(),
    }


# --- node_hour ------------------------------------------------------------------


def group_context(reader: Reader, config: SilverConfig) -> dict[str, pl.DataFrame]:
    """What every month of ``node_hour`` shares: ONS node → group, usable groups."""
    members = reader.silver("node_members", [NODE, GROUP, "in_target"]).collect()
    groups = (
        reader.silver("nodes", [GROUP, "usable"]).filter(pl.col("usable")).collect()
    )
    return {
        "members": members.filter(pl.col("in_target")).select(NODE, GROUP),
        "groups": groups.select(GROUP).sort(GROUP),
    }


def build_node_hour(
    window: Window,
    shared: dict[str, pl.DataFrame],
    reader: Reader,
    config: SilverConfig,
) -> Built:
    """``node_hour`` for one month: every usable group and hour.

    Inputs and targets count members differently (D-038). An input at T may only
    count the members that published a row at T: a member's span ends at its last
    row, so "expected within its span" would tell the input whether a silent member
    comes back. Targets may look ahead, so for them a member is expected over its
    whole span and a gap inside it blocks scoring. Columns:

    - ``input_capacity_factor``: output over capacity of the members whose
      value passes the causal rules (``input_valid``); null if none does.
    - ``capacity_mw``: capacity of the members that published a row at that hour
      (D-039); null if none did or none has a capacity yet. On every scored hour
      these are all the expected members, so MW = target × ``capacity_mw``.
    - ``share_present``: the share of ``capacity_mw`` that ``input_capacity_factor``
      covers (D-018). A D-032 mask lowers it; a member with no row does not.
    - ``limited_share``: share of ``capacity_mw`` under a limit, averaged over the
      hour's half-hours; unknown curtailment counts as 0 (D-018, D-038).
      ``limited_share_cnf``, ``_ene`` and ``_rel`` split it by reason.
    - ``target_capacity_factor``: the main score's target (D-022): measured
      capacity factor, only when every expected member is present, passes D-032
      and is known to be unlimited.
    - ``target_capacity_factor_train``: the training target and the second
      score's (D-022): ONS's estimate on limited hours, only when every expected
      member is present, passes D-032 and has a training value.
    - ``members_expected`` (span), ``members_published`` (row at the hour),
      ``members_valid`` (passes the causal rules): counts behind the above.
    """
    hours = hour_grid(window)
    rows = (
        reader.silver(
            "ons_node_hour",
            [
                NODE,
                TIME,
                "generation_mw",
                "capacity_mw",
                "curtailment_known",
                "limited_halfhours",
                *HALFHOURS_BY_REASON.values(),
                "train_generation_mw",
                "target_valid",
                "input_valid",
                "row_present",
            ],
        )
        .filter(window.contains())
        .join(shared["members"].lazy(), on=NODE)
    )

    valid = pl.col("input_valid")
    published = pl.col("row_present")
    capacity = pl.col("capacity_mw")
    expected = capacity.sum()
    published_capacity = capacity.filter(published).sum()
    complete = (
        pl.col("target_valid").all() & capacity.is_not_null().all() & (expected > 0)
    )
    unlimited = (pl.col("curtailment_known") & (pl.col("limited_halfhours") == 0)).all()
    trainable = pl.col("train_generation_mw").is_not_null().all()

    def limited_share(halfhours: str) -> pl.Expr:
        """Share of the published capacity limited, from a count of half-hours."""
        limited = (capacity * pl.col(halfhours).fill_null(0)).filter(published).sum()
        return _share(limited / 2, published_capacity)

    aggregated = rows.group_by(GROUP, TIME).agg(
        pl.len().cast(pl.UInt32).alias("members_expected"),
        published.sum().cast(pl.UInt32).alias("members_published"),
        valid.sum().cast(pl.UInt32).alias("members_valid"),
        _ratio(
            pl.col("generation_mw").filter(valid).sum(), capacity.filter(valid).sum()
        ).alias("input_capacity_factor"),
        pl.when(published_capacity > 0).then(published_capacity).alias("capacity_mw"),
        _share(capacity.filter(valid).sum(), published_capacity).alias("share_present"),
        limited_share("limited_halfhours").alias("limited_share"),
        *(
            limited_share(HALFHOURS_BY_REASON[reason]).alias(column)
            for reason, column in SHARE_BY_REASON.items()
        ),
        pl.when(complete & unlimited)
        .then(pl.col("generation_mw").sum() / expected)
        .alias("target_capacity_factor"),
        pl.when(complete & trainable)
        .then(pl.col("train_generation_mw").sum() / expected)
        .alias("target_capacity_factor_train"),
    )

    frame = (
        shared["groups"]
        .lazy()
        .join(pl.DataFrame(hours).lazy(), how="cross")
        .join(aggregated, on=[GROUP, TIME], how="left")
        .with_columns(
            pl.col("members_expected", "members_published", "members_valid").fill_null(
                0
            )
        )
        .collect()
    )

    counts = {
        "group_hours": frame.height,
        "without_members": int((frame["members_expected"] == 0).sum()),
        "capacity_mw_null": frame["capacity_mw"].null_count(),
        "input_capacity_factor_null": frame["input_capacity_factor"].null_count(),
        "target_capacity_factor_null": frame["target_capacity_factor"].null_count(),
        "target_capacity_factor_train_null": frame[
            "target_capacity_factor_train"
        ].null_count(),
    }
    return Built(frame, counts)


def _ratio(numerator: pl.Expr, denominator: pl.Expr) -> pl.Expr:
    """``numerator / denominator``, null where the denominator is not positive."""
    return pl.when(denominator > 0).then(numerator / denominator)


def _share(part: pl.Expr, whole: pl.Expr) -> pl.Expr:
    """:func:`_ratio` of a part to its whole (unitless), exactly 1 when within
    :data:`SHARE_TOLERANCE` of it.

    The two sums add the same capacities in an order that varies between builds, so a
    complete share can land a rounding step off 1, which ``share < 1`` would count as
    partial (D-038, R5).
    """
    ratio = _ratio(part, whole)
    return pl.when((ratio - 1).abs() <= SHARE_TOLERANCE).then(1.0).otherwise(ratio)
