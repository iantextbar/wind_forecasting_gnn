"""Queries for the silver EDA (``08_silver_eda``): quality checks and data figures.

Silver times are UTC labels at the **end** of each interval (D-038). Calendar keys
(split, local month, local hour, season) are therefore taken from the interval's
**start** in Brasília time, the clock D-020's split bounds and the daily cycle are
stated in.

Every query selects its columns up front and aggregates by small keys (split,
region, month, hour, group) with the streaming engine; none groups by (entity,
time), which the 3 GB machine cannot hold (D-031). Functions that do the arithmetic
take LazyFrames, so tests run them on small frames.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from scripts.silver.build import META_FILENAME, LayerReader
from scripts.silver.config import SilverConfig
from scripts.silver.nodes import CONJUNTO, DETAIL, GROUP, NODE, ONS_TIME, PLANT, node_of
from scripts.silver.schemas import MAX_INPUT_CAPACITY_FACTOR
from scripts.silver.target import valid_wind_reading
from scripts.silver.time import (
    HALF_HOUR,
    HOUR,
    ONS_TIME_ZONE,
    TIME,
    local_to_utc,
    month_windows,
    ons_bounds,
    ons_interval_end,
)
from scripts.utils.geo import haversine_km, weighted_centre
from scripts.utils.paths import DataPaths

logger = logging.getLogger(__name__)

# D-020: chronological splits, Brasília local time, each [previous end, end).
SPLITS: tuple[tuple[str, datetime], ...] = (
    ("train", datetime(2024, 11, 1)),
    ("validation", datetime(2025, 11, 1)),
    ("test", datetime(2026, 11, 1)),
)
SPLIT_NAMES = tuple(name for name, _ in SPLITS)
# Meteorological seasons by local month; named by months, not by "summer", so the
# southern-hemisphere reading is unambiguous.
SEASONS: dict[int, str] = {
    12: "DJF", 1: "DJF", 2: "DJF",
    3: "MAM", 4: "MAM", 5: "MAM",
    6: "JJA", 7: "JJA", 8: "JJA",
    9: "SON", 10: "SON", 11: "SON",
}  # fmt: skip
SEASON_ORDER = ("DJF", "MAM", "JJA", "SON")
# A group-hour is active when at least one ONS node is expected to publish (D-038):
# before its first member starts, a group has no data to score or use.
ACTIVE = pl.col("members_expected") > 0
# Two capacity factors computed from the same MW values differ only by float
# rounding beyond this.
CAPACITY_FACTOR_TOLERANCE = 1e-9
FULL_CIRCLE_DEG = 360.0

NODE_HOUR_FLAGS = (
    "zero_without_cause",
    "stuck_value",
    "above_capacity",
    "capacity_missing",
)


# --- reading ------------------------------------------------------------------


def scan(paths: DataPaths, table: str, columns: Sequence[str]) -> pl.LazyFrame:
    """One silver table, columns selected up front."""
    return LayerReader(paths).silver(table, columns)


def metadata(paths: DataPaths, table: str) -> dict:
    """The table's ``_silver_meta.json``."""
    return json.loads((paths.silver / table / META_FILENAME).read_text())


def provenance(paths: DataPaths, tables: Sequence[str]) -> pl.DataFrame:
    """Rows, fingerprint, build time and commit of each table, for the notebook."""
    fields = ("rows", "fingerprint", "built_at_utc", "git_commit")
    return pl.DataFrame(
        [{"table": t} | {k: str(metadata(paths, t)[k]) for k in fields} for t in tables]
    )


def regions(paths: DataPaths) -> pl.LazyFrame:
    """``stable_group`` → ``region``, ``state`` (silver ``nodes``)."""
    return scan(paths, "nodes", [GROUP, "region", "state"])


def weather_with_regions(paths: DataPaths) -> pl.LazyFrame:
    """``node_weather_hour`` (u/v at 100 m) with each group's region."""
    return scan(paths, "node_weather_hour", [GROUP, TIME, "u100", "v100"]).join(
        regions(paths).select(GROUP, "region"), on=GROUP, how="left"
    )


def ons_hours_with_regions(paths: DataPaths, columns: Sequence[str]) -> pl.LazyFrame:
    """``ons_node_hour`` columns with each ONS node's group and region."""
    members = scan(paths, "node_members", [NODE, GROUP])
    return (
        scan(paths, "ons_node_hour", [NODE, *columns])
        .join(members, on=NODE, how="left")
        .join(regions(paths).select(GROUP, "region"), on=GROUP, how="left")
    )


# --- calendar keys --------------------------------------------------------------


def split_of(col: str = TIME) -> pl.Expr:
    """D-020 split of an end-labelled UTC time.

    An interval [label − step, label) starts before a local bound B iff label ≤ B
    in UTC, for labels and bounds on the step's grid; no step is needed.
    """
    expr = pl.lit(None, dtype=pl.String)
    for name, end in reversed(SPLITS):
        expr = (
            pl.when(pl.col(col) <= local_to_utc(end)).then(pl.lit(name)).otherwise(expr)
        )
    return expr.alias("split")


def with_calendar(frame: pl.LazyFrame, step: timedelta = HOUR) -> pl.LazyFrame:
    """Add ``split``, ``month``, ``hour`` (local, interval start) and ``season``."""
    start = (pl.col(TIME) - step).dt.convert_time_zone(ONS_TIME_ZONE)

    return frame.with_columns(
        split_of(),
        start.dt.month().alias("month"),
        start.dt.hour().alias("hour"),
        start.dt.month()
        .replace_strict(SEASONS, return_dtype=pl.String)
        .alias("season"),
    )


# --- A1: grid and nulls ---------------------------------------------------------


def grid_summary(frame: pl.LazyFrame, entity: str) -> pl.DataFrame:
    """Per entity: rows, distinct times, first and last time.

    On a complete grid without duplicates, rows = distinct times = the hours
    between first and last, for every entity.
    """
    return (
        frame.group_by(entity)
        .agg(
            pl.len().alias("rows"),
            pl.col(TIME).n_unique().alias("times"),
            pl.col(TIME).min().alias("first"),
            pl.col(TIME).max().alias("last"),
        )
        .with_columns(
            ((pl.col("last") - pl.col("first")) / HOUR + 1).cast(pl.Int64).alias("span")
        )
        .sort(entity)
        .collect(engine="streaming")
    )


def null_counts(frame: pl.LazyFrame, columns: Sequence[str]) -> pl.DataFrame:
    """Per split, active or not: rows and nulls of each column (long format)."""
    wide = (
        with_calendar(frame)
        .with_columns(ACTIVE.alias("active"))
        .group_by("split", "active")
        .agg(pl.len().alias("rows"), *[pl.col(c).null_count() for c in columns])
        .collect(engine="streaming")
    )
    return (
        wide.unpivot(
            index=["split", "active", "rows"],
            variable_name="column",
            value_name="nulls",
        )
        .with_columns((pl.col("nulls") / pl.col("rows")).alias("null_share"))
        .sort("column", "active", "split")
    )


# --- shared aggregate: shares and means over active group-hours -------------------


def active_metrics() -> dict[str, pl.Expr]:
    """Named per-row quantities averaged over active group-hours.

    ``*_present`` are coverage shares; ``*_mean`` are means of capacity factors over
    the hours that have them (nulls skipped).
    """
    return {
        "input_present": pl.col("input_capacity_factor").is_not_null(),
        "main_score_present": pl.col("target_capacity_factor").is_not_null(),
        "train_target_present": pl.col("target_capacity_factor_train").is_not_null(),
        "limited": pl.col("limited_share") > 0,
        "limited_share_mean": pl.col("limited_share"),
        "partial_input": pl.col("share_present") < 1,
        "input_capacity_factor_mean": pl.col("input_capacity_factor"),
        "target_capacity_factor_mean": pl.col("target_capacity_factor"),
        "target_capacity_factor_train_mean": pl.col("target_capacity_factor_train"),
    }


NODE_HOUR_METRIC_COLUMNS = [
    GROUP,
    TIME,
    "members_expected",
    "input_capacity_factor",
    "share_present",
    "limited_share",
    "target_capacity_factor",
    "target_capacity_factor_train",
]


def active_means(
    frame: pl.LazyFrame, by: Sequence[str], group_regions: pl.LazyFrame | None = None
) -> pl.DataFrame:
    """Active hours and every :func:`active_metrics` mean per ``by`` key.

    ``by`` may name ``split``, ``month``, ``hour``, ``season``, ``stable_group``,
    ``region`` (needs ``group_regions``) or ``month_start`` (the local month).
    """
    lf = with_calendar(frame).filter(ACTIVE)
    if group_regions is not None:
        lf = lf.join(group_regions, on=GROUP, how="left")
    if "month_start" in by:
        lf = lf.with_columns(
            (pl.col(TIME) - HOUR)
            .dt.convert_time_zone(ONS_TIME_ZONE)
            .dt.truncate("1mo")
            .dt.date()
            .alias("month_start")
        )

    return (
        lf.group_by(by)
        .agg(
            pl.len().alias("active_hours"),
            pl.col(GROUP).n_unique().alias("groups"),
            *[expr.mean().alias(name) for name, expr in active_metrics().items()],
        )
        .sort(by)
        .collect(engine="streaming")
    )


# --- A2: lifecycles ---------------------------------------------------------------


def group_lifecycles(frame: pl.LazyFrame) -> pl.DataFrame:
    """Per group: first and last active hour, gaps inside, and member counts.

    ``inactive_inside`` counts hours with no expected member between the first and
    last active hour: a group that stops and restarts. ``first_target`` is the
    first hour with a main-score target.
    """
    active_time = pl.col(TIME).filter(ACTIVE)

    return (
        frame.group_by(GROUP)
        .agg(
            active_time.min().alias("first_active"),
            active_time.max().alias("last_active"),
            ACTIVE.sum().alias("active_hours"),
            pl.col(TIME)
            .filter(pl.col("target_capacity_factor").is_not_null())
            .min()
            .alias("first_target"),
            pl.col("members_expected").filter(ACTIVE).min().alias("members_min"),
            pl.col("members_expected").max().alias("members_max"),
        )
        .with_columns(
            (
                ((pl.col("last_active") - pl.col("first_active")) / HOUR + 1).cast(
                    pl.Int64
                )
                - pl.col("active_hours")
            ).alias("inactive_inside")
        )
        .sort("first_active", GROUP)
        .collect(engine="streaming")
    )


def capacity_at(frame: pl.LazyFrame, instants: Sequence[datetime]) -> pl.DataFrame:
    """Installed capacity (MW) summed over ONS nodes with a row at each instant.

    ``frame``: ``ons_node_hour`` (``node``, ``time``, ``capacity_mw``), joined to a
    ``region`` column. Capacity is carried within each node's span (D-032), so a
    node counts from its first to its last target hour.
    """
    wanted = pl.Series(TIME, list(instants), dtype=pl.Datetime("us", "UTC"))

    return (
        frame.filter(pl.col(TIME).is_in(wanted.implode()))
        .group_by(TIME, "region")
        .agg(pl.col("capacity_mw").sum(), pl.len().alias("ons_nodes"))
        .sort(TIME, "region")
        .collect(engine="streaming")
    )


# --- A3: consistency between inputs and targets -----------------------------------


def consistency_counts(frame: pl.LazyFrame) -> pl.DataFrame:
    """Per split: rows meeting each condition and those breaking an expectation.

    Expectations (D-038):
    - ``input_capacity_factor`` equals ``target_capacity_factor`` where both
      exist and every expected member is valid; elsewhere the input covers fewer
      members and may differ.
    - ``target_capacity_factor`` exists ⇒ ``target_capacity_factor_train``
      exists and equals it (unlimited hours keep the measured value).
    - ``target_capacity_factor`` exists ⇒ no limit in the hour
      (``limited_share`` = 0).
    - ``target_capacity_factor_train`` ≥ ``input_capacity_factor`` where every
      expected member is valid: the training value is the larger of published
      output and ONS's estimate.
    - ``input_capacity_factor`` ≤ 1.02 (contract); targets may exceed it (kept,
      D-038).
    """
    both = (
        pl.col("input_capacity_factor").is_not_null()
        & pl.col("target_capacity_factor").is_not_null()
    )
    all_valid = pl.col("members_valid") == pl.col("members_expected")
    differs = (
        pl.col("input_capacity_factor") - pl.col("target_capacity_factor")
    ).abs() > CAPACITY_FACTOR_TOLERANCE
    main = pl.col("target_capacity_factor").is_not_null()
    train_and_input = (
        pl.col("target_capacity_factor_train").is_not_null()
        & pl.col("input_capacity_factor").is_not_null()
    )

    checks = {
        "input_and_target": both,
        "input_ne_target": both & differs,
        "input_ne_target_all_valid": both & differs & all_valid,
        "target_without_train_target": main
        & pl.col("target_capacity_factor_train").is_null(),
        "target_ne_train_target": main
        & (
            (
                pl.col("target_capacity_factor")
                - pl.col("target_capacity_factor_train")
            ).abs()
            > CAPACITY_FACTOR_TOLERANCE
        ),
        "target_while_limited": main & (pl.col("limited_share") > 0),
        "train_target_below_input_all_valid": train_and_input
        & all_valid
        & (
            pl.col("target_capacity_factor_train")
            < pl.col("input_capacity_factor") - CAPACITY_FACTOR_TOLERANCE
        ),
        "target_above_1_02": pl.col("target_capacity_factor")
        > MAX_INPUT_CAPACITY_FACTOR,
        "train_target_above_1_02": pl.col("target_capacity_factor_train")
        > MAX_INPUT_CAPACITY_FACTOR,
    }

    return (
        with_calendar(frame)
        .group_by("split")
        .agg(
            *[expr.fill_null(False).sum().alias(name) for name, expr in checks.items()]
        )
        .sort("split")
        .collect(engine="streaming")
    )


INPUT_TARGET_CLASSES = (
    "all valid, unlimited",
    "all valid, limited",
    "partial input",
    "no valid member",
)


def input_target_class() -> pl.Expr:
    """Which members the input counts and whether the hour is limited.

    The input averages only the members passing the causal rules
    (``members_valid``); the targets need all of them. On a limited hour the input
    is the measured, curtailed output, the training target ONS's estimate.
    """
    valid, expected = pl.col("members_valid"), pl.col("members_expected")
    return (
        pl.when(valid == 0)
        .then(pl.lit("no valid member"))
        .when(valid < expected)
        .then(pl.lit("partial input"))
        .when(pl.col("limited_share") > 0)
        .then(pl.lit("all valid, limited"))
        .otherwise(pl.lit("all valid, unlimited"))
    )


def input_target_gaps(frame: pl.LazyFrame) -> pl.DataFrame:
    """Per split and :func:`input_target_class`: coverage and the training gap.

    Over active group-hours. ``gap_mean`` and ``gap_differs`` are over hours with
    both the input and the training target: mean of ``target_capacity_factor_train
    − input_capacity_factor``, and the share where they differ.
    """
    both = (
        pl.col("input_capacity_factor").is_not_null()
        & pl.col("target_capacity_factor_train").is_not_null()
    )
    gap = pl.col("target_capacity_factor_train") - pl.col("input_capacity_factor")

    return (
        with_calendar(frame)
        .filter(ACTIVE)
        .with_columns(input_target_class().alias("class"))
        .group_by("split", "class")
        .agg(
            pl.len().alias("hours"),
            pl.col("input_capacity_factor").is_not_null().mean().alias("input_present"),
            pl.col("target_capacity_factor").is_not_null().mean().alias("main_present"),
            pl.col("target_capacity_factor_train")
            .is_not_null()
            .mean()
            .alias("train_present"),
            both.sum().alias("both"),
            gap.filter(both).mean().alias("gap_mean"),
            (gap.abs() > CAPACITY_FACTOR_TOLERANCE)
            .filter(both)
            .mean()
            .alias("gap_differs"),
        )
        .with_columns(
            (pl.col("hours") / pl.col("hours").sum().over("split")).alias("share"),
            pl.col("class").cast(pl.Enum(INPUT_TARGET_CLASSES)),
        )
        .sort("split", "class")
        .collect(engine="streaming")
    )


def causal_mask_differences(frame: pl.LazyFrame) -> pl.DataFrame:
    """Per split: published ONS node-hours whose input and target masks disagree.

    ``frame``: ``ons_node_hour``. A rule's decided form may look ahead (targets),
    its causal form may not (inputs), so they can disagree in both directions:
    ``*_input_only``: the causal form masks, the decided form does not;
    ``*_target_only``: the reverse.
    """
    pairs = {
        "stuck_value": ("stuck_value_causal", "stuck_value"),
        "above_capacity": ("above_capacity_causal", "above_capacity"),
    }
    counts = {}
    for name, (causal, decided) in pairs.items():
        counts[f"{name}_input_only"] = pl.col(causal) & ~pl.col(decided)
        counts[f"{name}_target_only"] = pl.col(decided) & ~pl.col(causal)
    counts["input_masked_target_kept"] = pl.col("target_valid") & ~pl.col("input_valid")
    counts["target_masked_input_kept"] = pl.col("input_valid") & ~pl.col("target_valid")

    return (
        with_calendar(frame.filter(pl.col("row_present")))
        .group_by("split")
        .agg(
            pl.len().alias("published_node_hours"),
            *[expr.sum().alias(name) for name, expr in counts.items()],
        )
        .sort("split")
        .collect(engine="streaming")
    )


TARGET_NULL_REASONS = (
    "present",
    "member row missing",
    "member masked (D-032)",
    "limited",
    "limited, no usable estimate",
    "other",
)


def target_null_reason(column: str) -> pl.Expr:
    """Why ``column`` (a ``node_hour`` target) is null on an active group-hour.

    Both targets need every expected member present and passing D-032 (D-038); the
    main score also needs no limit, the training target a usable ONS estimate on
    limited hours. Reasons are checked in :data:`TARGET_NULL_REASONS` order, so an
    hour counts once, under its first reason. ``node_hour`` records only the
    *causal* D-032 count (``members_valid``), so hours masked only by a look-ahead
    form (the later hours of a stuck run, later capacity), with unknown curtailment
    (which ``limited_share`` counts as 0) or with no capacity fall under "other".
    """
    limited = pl.col("limited_share") > 0
    limit_reason = (
        "limited"
        if column == "target_capacity_factor"
        else ("limited, no usable estimate")
    )

    return (
        pl.when(pl.col(column).is_not_null())
        .then(pl.lit("present"))
        .when(pl.col("members_published") < pl.col("members_expected"))
        .then(pl.lit("member row missing"))
        .when(pl.col("members_valid") < pl.col("members_expected"))
        .then(pl.lit("member masked (D-032)"))
        .when(limited.fill_null(False))
        .then(pl.lit(limit_reason))
        .otherwise(pl.lit("other"))
    )


def target_null_reasons(frame: pl.LazyFrame, by: Sequence[str]) -> pl.DataFrame:
    """Share of active group-hours under each :func:`target_null_reason`, per ``by``.

    ``frame``: ``node_hour`` with ``members_expected``, ``members_published``,
    ``members_valid``, ``limited_share`` and both targets. Long format: one row per
    ``by`` key, target and reason; ``share`` sums to 1 per key and target.
    """
    targets = ("target_capacity_factor", "target_capacity_factor_train")
    lf = with_calendar(frame).filter(ACTIVE)

    out = pl.concat(
        [
            lf.group_by(*by, target_null_reason(t).alias("reason"))
            .agg(pl.len().alias("hours"))
            .with_columns(pl.lit(t).alias("target"))
            for t in targets
        ]
    ).collect(engine="streaming")
    return (
        out.with_columns(
            (pl.col("hours") / pl.col("hours").sum().over(*by, "target")).alias("share")
        )
        .with_columns(
            pl.col("reason").cast(pl.Enum(TARGET_NULL_REASONS)),
            pl.col("target").cast(pl.Enum(targets)),
        )
        .sort(*by, "target", "reason")
    )


def ons_reasons(frame: pl.LazyFrame) -> pl.DataFrame:
    """Per split: ONS node-hours by D-032 flag, curtailment state and validity.

    ``frame``: ``ons_node_hour``. Shares are of all node-hours in the nodes' spans.
    """
    counts = {
        "row_missing": ~pl.col("row_present"),
        **{flag: pl.col(flag) for flag in NODE_HOUR_FLAGS},
        "curtailment_unknown": ~pl.col("curtailment_known"),
        "limited": pl.col("limited_halfhours") > 0,
        "target_invalid": ~pl.col("target_valid"),
        "input_invalid": ~pl.col("input_valid"),
    }

    return (
        with_calendar(frame)
        .group_by("split")
        .agg(
            pl.len().alias("node_hours"),
            *[
                expr.fill_null(False).mean().alias(name)
                for name, expr in counts.items()
            ],
            # D-032/D-038 state masked shares over published rows.
            (~pl.col("target_valid"))
            .filter(pl.col("row_present"))
            .mean()
            .alias("target_invalid_of_present"),
            (~pl.col("input_valid"))
            .filter(pl.col("row_present"))
            .mean()
            .alias("input_invalid_of_present"),
        )
        .sort("split")
        .collect(engine="streaming")
    )


# --- A4: measured wind against ERA5 ----------------------------------------------


def wind_agreement(measured: pl.LazyFrame, era5: pl.LazyFrame) -> pl.DataFrame:
    """Per ONS node and split: Pearson r, bias and pairs of ERA5 vs measured speed.

    ``measured``: ``node``, ``stable_group``, ``time``, ``wind_ms`` (hourly mean
    ending at ``time``). ``era5``: ``stable_group``, ``time``, ``u100``, ``v100``
    (instantaneous at ``time``). Lag 0: D-038 found r equal at t and t − 1 h.
    Bias is ERA5 at 100 m minus measured (nacelle height, so not zero by design).
    """
    speed = era5_speed().alias("era5_ms")
    pairs = (
        measured.filter(pl.col("wind_ms").is_not_null())
        .join(era5.with_columns(speed), on=[GROUP, TIME], how="inner")
        .filter(pl.col("era5_ms").is_not_null())
    )
    stats = [
        pl.len().alias("pairs"),
        # A node whose measured wind never varies has no correlation (null, not NaN).
        pl.corr("wind_ms", "era5_ms").fill_nan(None).alias("r"),
        (pl.col("era5_ms") - pl.col("wind_ms")).mean().alias("bias_ms"),
        pl.col("wind_ms").mean().alias("measured_mean_ms"),
    ]

    by_split = with_calendar(pairs).group_by(NODE, GROUP, "split").agg(stats)
    overall = (
        pairs.group_by(NODE, GROUP)
        .agg(stats)
        .with_columns(pl.lit("all").alias("split"))
    )

    return (
        pl.concat([by_split, overall.select(by_split.collect_schema().names())])
        .sort(NODE, "split")
        .collect(engine="streaming")
    )


def wind_agreement_all(paths: DataPaths) -> pl.DataFrame:
    """:func:`wind_agreement` over every ``ons_node_hour`` part (a batch of nodes).

    Part by part, so each join holds about 20 nodes' hours, not the whole period.
    """
    members = scan(paths, "node_members", [NODE, GROUP]).collect()
    out = []
    for part in metadata(paths, "ons_node_hour")["parts"]:
        measured = (
            pl.scan_parquet(paths.silver / "ons_node_hour" / part["part"])
            .select(NODE, TIME, "wind_ms")
            .join(members.lazy(), on=NODE, how="inner")
        )
        groups = measured.select(GROUP).unique().collect()[GROUP]
        era5 = scan(paths, "node_weather_hour", [GROUP, TIME, "u100", "v100"]).filter(
            pl.col(GROUP).is_in(groups.implode())
        )
        out.append(wind_agreement(measured, era5))
        logger.debug("wind agreement: %s, %d groups", part["part"], groups.len())

    return pl.concat(out).sort(NODE, "split")


# Per plant, r over fewer hourly pairs than about a month is too noisy to compare with
# the node's: at r ≈ 0.8, 720 pairs give a standard error near 0.013.
MIN_PLANT_PAIRS = 720
# Sums from which Pearson r and the bias are rebuilt after adding months together.
_PAIR_SUMS = ("n", "sx", "sy", "sxx", "syy", "sxy")


def plant_hourly_wind(detail: pl.LazyFrame, config: SilverConfig) -> pl.LazyFrame:
    """Hourly mean of each plant's valid wind readings (m/s), ending at ``time``.

    ``detail``: bronze plant detail (``id_ons``, ``id_ons_conjuntousina``,
    ``din_instante``, ``val_ventoverificado``, ``flg_dadoventoinvalido``).
    Readings pass silver's own rule (:func:`valid_wind_reading`); the hour labelled
    t holds the half-hours labelled t − 30 min and t, as in ``ons_node_hour``.
    Returns ``id_ons``, ``node``, ``time``, ``wind_ms``.
    """
    aliases = dict(config.node_aliases)
    end = ons_interval_end(ONS_TIME, HALF_HOUR)

    return (
        detail.filter(valid_wind_reading(config))
        .select(
            PLANT,
            node_of(pl.col(PLANT), pl.col(CONJUNTO)).replace(aliases).alias(NODE),
            hour_of_half_hour(end).alias(TIME),
            pl.col("val_ventoverificado").alias("wind_ms"),
        )
        .group_by(PLANT, NODE, TIME)
        .agg(pl.col("wind_ms").mean())
    )


def plant_pair_sums(
    hourly: pl.DataFrame, members: pl.DataFrame, era5: pl.DataFrame
) -> pl.DataFrame:
    """Per plant, ONS node, group and split: sums for r and bias against ERA5.

    ``hourly``: :func:`plant_hourly_wind`. ``members``: ``node`` → ``stable_group``.
    ``era5``: ``stable_group``, ``time``, ``u100``, ``v100`` at the group's centre.
    x is the measured wind, y ERA5's 100 m speed; sums add across months.

    Takes one month's frames, already collected, and joins them in memory: about
    0.4M rows, peaking near 350 MB. As one lazy plan from the bronze scan, the same
    month went past 900 MB on either engine (polars 2.1.0, measured 2026-12-09).
    """
    speed = era5_speed()
    x, y = pl.col("wind_ms"), pl.col("era5_ms")

    pairs = (
        hourly.lazy()
        .join(members.lazy(), on=NODE, how="inner")
        .join(
            era5.lazy().select(GROUP, TIME, speed.alias("era5_ms")),
            on=[GROUP, TIME],
            how="inner",
        )
        .filter(y.is_not_null())
    )
    return (
        with_calendar(pairs)
        .group_by(PLANT, NODE, GROUP, "split")
        .agg(
            pl.len().alias("n"),
            x.sum().alias("sx"),
            y.sum().alias("sy"),
            (x * x).sum().alias("sxx"),
            (y * y).sum().alias("syy"),
            (x * y).sum().alias("sxy"),
        )
        .collect()
    )


def pair_stats(sums: pl.DataFrame, by: Sequence[str]) -> pl.DataFrame:
    """Pearson r, bias (ERA5 − measured, m/s) and pairs from summed pair sums.

    r is null where either series is constant (a dead sensor reads 0 throughout).
    """
    n = pl.col("n")
    cov = n * pl.col("sxy") - pl.col("sx") * pl.col("sy")
    var_x = n * pl.col("sxx") - pl.col("sx").pow(2)
    var_y = n * pl.col("syy") - pl.col("sy").pow(2)

    return (
        sums.group_by(by)
        .agg(pl.col(_PAIR_SUMS).sum())
        .with_columns(
            pl.when((var_x > 0) & (var_y > 0))
            .then(cov / (var_x * var_y).sqrt())
            .alias("r"),
            ((pl.col("sy") - pl.col("sx")) / n).alias("bias_ms"),
        )
        .rename({"n": "pairs"})
        .drop(_PAIR_SUMS[1:])
        .sort(by)
    )


def wind_agreement_plants(
    paths: DataPaths, config: SilverConfig | None = None
) -> pl.DataFrame:
    """:func:`pair_stats` per plant and split (and ``"all"``), month by month.

    Reads the bronze plant detail, since silver keeps only node sums of wind. One
    month at a time: the hourly per-plant table of a month is small, and only the
    sums are kept.
    """
    config = config or SilverConfig()
    detail = LayerReader(paths).bronze(
        DETAIL,
        [PLANT, CONJUNTO, ONS_TIME, "val_ventoverificado", "flg_dadoventoinvalido"],
    )
    members = scan(paths, "node_members", [NODE, GROUP]).collect()
    era5 = scan(paths, "node_weather_hour", [GROUP, TIME, "u100", "v100"])

    sums = []
    for window in month_windows(config):
        start, end = ons_bounds(window, HALF_HOUR)
        month = detail.filter(pl.col(ONS_TIME).is_between(start, end, closed="left"))
        hourly = (
            plant_hourly_wind(month, config)
            .filter(window.contains())
            .collect(engine="streaming")
        )
        weather = era5.filter(window.contains()).collect(engine="streaming")
        sums.append(plant_pair_sums(hourly, members, weather))
        logger.debug("plant wind agreement: %s", window.start.date())
    sums = pl.concat(sums)

    keys = [PLANT, NODE, GROUP]
    return pl.concat(
        [
            pair_stats(sums, [*keys, "split"]),
            pair_stats(sums, keys).with_columns(pl.lit("all").alias("split")),
        ],
        how="diagonal",
    ).sort(*keys, "split")


def plant_positions(
    plants: pl.DataFrame, turbines: pl.DataFrame, nodes: pl.DataFrame
) -> pl.DataFrame:
    """Each plant's position and its distance to where ERA5 is read for it.

    ``plants``: silver ``plants`` (``plant``, ``ceg_key``, ``stable_group``).
    ``turbines``: silver ``turbines``; operating turbines with a rating are
    weighted by it, as silver does for groups (D-007). ``nodes``: group centres,
    the points ERA5 is interpolated to (``node_weather_hour``, D-003).

    Returns per plant: ``id_ons``, ``stable_group``, ``turbines``, ``plant_mw``,
    plant ``latitude`` / ``longitude`` (null without SIGEL turbines) and
    ``distance_km`` to its group's centre.
    """
    located = turbines.filter(pl.col("operating") & pl.col("rated_mw").is_not_null())
    centres = weighted_centre(
        located, "ceg_key", "rated_mw", "latitude", "longitude"
    ).join(
        located.group_by("ceg_key").agg(
            pl.len().alias("turbines"), pl.col("rated_mw").sum().alias("plant_mw")
        ),
        on="ceg_key",
    )
    group_centres = nodes.select(
        GROUP,
        pl.col("latitude").alias("era5_lat"),
        pl.col("longitude").alias("era5_lon"),
    )

    return (
        plants.select(pl.col("plant").alias(PLANT), "ceg_key", GROUP)
        .join(centres, on="ceg_key", how="left")
        .join(group_centres, on=GROUP, how="left")
        .with_columns(
            haversine_km(
                pl.col("latitude"),
                pl.col("longitude"),
                pl.col("era5_lat"),
                pl.col("era5_lon"),
            ).alias("distance_km")
        )
        .drop("ceg_key", "era5_lat", "era5_lon")
        .sort(PLANT)
    )


def plant_agreement_by_node(plants: pl.DataFrame) -> pl.DataFrame:
    """Per ONS node and split: mean, min and spread of its plants' r.

    Plants with fewer than :data:`MIN_PLANT_PAIRS` pairs or no r are left out of the
    mean; ``plants`` counts those kept. Each plant weighs the same.
    """
    kept = plants.filter(
        (pl.col("pairs") >= MIN_PLANT_PAIRS) & pl.col("r").is_not_null()
    )
    return (
        kept.group_by(NODE, GROUP, "split")
        .agg(
            pl.len().alias("plants"),
            pl.col("r").mean().alias("r_plant_mean"),
            pl.col("r").min().alias("r_plant_min"),
            pl.col("r").std().alias("r_plant_sd"),
            pl.col(PLANT).sort_by("r").first().alias("worst_plant"),
        )
        .sort(NODE, "split")
    )


# --- B6: capacity-factor histograms ---------------------------------------------


def capacity_factor_histogram(
    frame: pl.LazyFrame, column: str, width: float, group_regions: pl.LazyFrame
) -> pl.DataFrame:
    """Counts of ``column`` in bins of ``width`` per region and split (active hours).

    ``bin`` is the bin's lower edge. Values above 1 keep their own bins.
    """
    return (
        with_calendar(frame)
        .filter(ACTIVE & pl.col(column).is_not_null())
        .join(group_regions, on=GROUP, how="left")
        .with_columns(((pl.col(column) / width).floor() * width).round(6).alias("bin"))
        .group_by("region", "split", "bin")
        .agg(pl.len().alias("hours"))
        .with_columns(
            (pl.col("hours") / pl.col("hours").sum().over("region", "split")).alias(
                "share"
            )
        )
        .sort("region", "split", "bin")
        .collect(engine="streaming")
    )


# --- B7: wind roses ---------------------------------------------------------------


def rose_counts(
    frame: pl.LazyFrame, sectors: int, speed_edges: Sequence[float]
) -> pl.DataFrame:
    """Share of hours per direction sector and speed bin, per region and season.

    ``frame``: ``u100``, ``v100``, ``time``, ``region``. Direction is where the wind
    blows **from** (meteorological), clockwise from north; sector k is centred on
    k · 360/sectors. ``speed_bin`` k holds speeds in [edges[k−1], edges[k]) (bin 0
    below edges[0]).
    """
    width = FULL_CIRCLE_DEG / sectors
    direction = pl.arctan2(-pl.col("u100"), -pl.col("v100")).degrees() % FULL_CIRCLE_DEG
    speed = era5_speed()
    speed_bin = pl.sum_horizontal([(speed >= e).cast(pl.Int32) for e in speed_edges])

    return (
        with_calendar(
            frame.filter(pl.col("u100").is_not_null() & pl.col("v100").is_not_null())
        )
        .with_columns(
            (((direction + width / 2) // width) % sectors)
            .cast(pl.Int32)
            .alias("sector"),
            speed_bin.alias("speed_bin"),
        )
        .group_by("region", "season", "sector", "speed_bin")
        .agg(pl.len().alias("hours"))
        .with_columns(
            (pl.col("hours") / pl.col("hours").sum().over("region", "season")).alias(
                "share"
            ),
            (pl.col("sector") * width).alias("sector_deg"),
        )
        .sort("region", "season", "sector", "speed_bin")
        .collect(engine="streaming")
    )


# --- C: train-only questions ------------------------------------------------------


def train_end() -> datetime:
    """Last train label (UTC): the hour ending at the local train bound (D-020)."""
    return local_to_utc(SPLITS[0][1])


def reference_availability(frame: pl.LazyFrame) -> pl.DataFrame:
    """Half-hours by ``limited`` (true / false / null = unknown) and which MW exist.

    ``frame``: ``ons_node_halfhour``. ONS's estimate can be checked against measured
    output only where both exist on unlimited half-hours.
    """
    return (
        frame.group_by("limited")
        .agg(
            pl.len().alias("half_hours"),
            pl.col("reference_mw").is_not_null().mean().alias("with_reference"),
            pl.col("output_mw").is_not_null().mean().alias("with_output"),
            (pl.col("reference_mw").is_not_null() & pl.col("output_mw").is_not_null())
            .mean()
            .alias("with_both"),
        )
        .sort("limited", nulls_last=True)
        .collect(engine="streaming")
    )


def hour_of_half_hour(col: str | pl.Expr = TIME) -> pl.Expr:
    """Label of the hour holding an end-labelled half-hour (``…:30`` → next ``:00``).

    The hour labelled t holds the half-hours labelled t − 30 min and t (D-038).
    ``col``: a column name or an expression giving the half-hour end.
    """
    end = pl.col(col) if isinstance(col, str) else col
    return (end - HALF_HOUR).dt.truncate("1h") + HOUR


def era5_speed() -> pl.Expr:
    """ERA5 100 m wind speed (m/s) from the ``u100`` and ``v100`` components."""
    return (pl.col("u100").pow(2) + pl.col("v100").pow(2)).sqrt()


def reference_error_sums(
    halfhours: pl.LazyFrame, capacity: pl.LazyFrame, wind_bin_ms: float
) -> pl.DataFrame:
    """Sums of ONS's estimate error on unlimited half-hours, per key.

    Errors are in capacity-factor units.

    ``halfhours``: ``ons_node_halfhour``. ``capacity``: ``node``, ``time`` (hour
    label), ``capacity_mw`` from ``ons_node_hour``. Error = (estimate − measured
    output) / installed capacity. Keys: ``wind_valid`` (every plant of the node has
    valid measured wind, the condition silver's training value requires on limited
    half-hours), ``wind_bin`` (lower edge of the node's mean measured wind, m/s;
    null without a reading) and ``hour`` (local hour of the half-hour's start).
    Returns counts and sums so months can be added before dividing.
    """
    error = (pl.col("reference_mw") - pl.col("output_mw")) / pl.col("capacity_mw")
    wind = pl.col("wind_sum_ms") / pl.col("wind_readings")

    return (
        halfhours.filter(
            (pl.col("limited") == False)  # noqa: E712 (null = unknown, excluded)
            & pl.col("reference_mw").is_not_null()
            & pl.col("output_mw").is_not_null()
        )
        .with_columns(hour_of_half_hour().alias("hour_label"))
        .join(
            capacity.rename({TIME: "hour_label"}), on=[NODE, "hour_label"], how="inner"
        )
        .filter(pl.col("capacity_mw") > 0)
        .with_columns(
            (
                (pl.col("plants") > 0)
                & (pl.col("plants_valid_wind") == pl.col("plants"))
            ).alias("wind_valid"),
            pl.when(pl.col("wind_readings") > 0)
            .then((wind / wind_bin_ms).floor() * wind_bin_ms)
            .alias("wind_bin"),
            (pl.col(TIME) - HALF_HOUR)
            .dt.convert_time_zone(ONS_TIME_ZONE)
            .dt.hour()
            .alias("hour"),
            error.alias("error"),
        )
        .group_by("wind_valid", "wind_bin", "hour")
        .agg(
            pl.len().alias("n"),
            pl.col("error").sum().alias("sum_error"),
            pl.col("error").abs().sum().alias("sum_abs"),
            pl.col("error").pow(2).sum().alias("sum_sq"),
            (pl.col("output_mw") / pl.col("capacity_mw"))
            .sum()
            .alias("sum_output_capacity_factor"),
        )
        .collect(engine="streaming")
    )


def reference_error_sums_train(paths: DataPaths, wind_bin_ms: float) -> pl.DataFrame:
    """:func:`reference_error_sums` over train, one monthly part at a time."""
    end = train_end()
    capacity = scan(paths, "ons_node_hour", [NODE, TIME, "capacity_mw"])
    halfhour_columns = [
        NODE, TIME, "limited", "reference_mw", "output_mw",
        "plants", "plants_valid_wind", "wind_sum_ms", "wind_readings",
    ]  # fmt: skip

    out = []
    for part in metadata(paths, "ons_node_halfhour")["parts"]:
        start = datetime.fromisoformat(part["time_start"])
        if start > end:
            continue
        last = datetime.fromisoformat(part["time_end"])
        halfhours = (
            pl.scan_parquet(paths.silver / "ons_node_halfhour" / part["part"])
            .select(halfhour_columns)
            .filter(pl.col(TIME) <= end)
        )
        hours = capacity.filter(pl.col(TIME).is_between(start, last + HOUR))
        out.append(reference_error_sums(halfhours, hours, wind_bin_ms))

    keys = ["wind_valid", "wind_bin", "hour"]
    return pl.concat(out).group_by(keys).agg(pl.all().sum()).sort(keys)


def error_metrics(sums: pl.DataFrame, by: Sequence[str]) -> pl.DataFrame:
    """Bias, MAE, RMSE and mean measured capacity factor from error sums, per key.

    All in capacity-factor units.
    """
    return (
        sums.group_by(by)
        .agg(
            pl.col(
                "n", "sum_error", "sum_abs", "sum_sq", "sum_output_capacity_factor"
            ).sum()
        )
        .with_columns(
            (pl.col("sum_error") / pl.col("n")).alias("bias"),
            (pl.col("sum_abs") / pl.col("n")).alias("mae"),
            (pl.col("sum_sq") / pl.col("n")).sqrt().alias("rmse"),
            (pl.col("sum_output_capacity_factor") / pl.col("n")).alias(
                "output_capacity_factor_mean"
            ),
        )
        .drop("sum_error", "sum_abs", "sum_sq", "sum_output_capacity_factor")
        .sort(by)
    )


TRAIN_FRAME_COLUMNS = [*NODE_HOUR_METRIC_COLUMNS, "members_valid", "members_published"]


def train_frame(paths: DataPaths) -> pl.DataFrame:
    """Active train group-hours of ``node_hour`` with ERA5 100 m speed (m/s).

    Month by month (both tables are parted by month). About 3.6M rows; groups are
    categorical to keep it small. Sorted by group and time.
    """
    end = train_end()
    speed = era5_speed().cast(pl.Float32)

    out = []
    for part in metadata(paths, "node_hour")["parts"]:
        start = datetime.fromisoformat(part["time_start"])
        if start > end:
            continue
        hours = (
            pl.scan_parquet(paths.silver / "node_hour" / part["part"])
            .select(TRAIN_FRAME_COLUMNS)
            .filter(ACTIVE & (pl.col(TIME) <= end))
        )
        weather = pl.scan_parquet(
            paths.silver / "node_weather_hour" / part["part"]
        ).select(GROUP, TIME, speed.alias("era5_ms"))
        out.append(
            hours.join(weather, on=[GROUP, TIME], how="left")
            .with_columns(pl.col(GROUP).cast(pl.Categorical))
            .collect(engine="streaming")
        )

    frame = pl.concat(out).sort(GROUP, TIME)
    logger.info("train frame: %d active group-hours", frame.height)
    return frame


def power_curves(frame: pl.DataFrame, bin_ms: float) -> pl.DataFrame:
    """Per group and ERA5 speed bin: hours and quantiles of the main-score target.

    Only hours with ``target_capacity_factor`` (measured, unlimited, D-022).
    ``bin`` is the bin's lower edge, m/s.
    """
    return (
        frame.filter(
            pl.col("target_capacity_factor").is_not_null()
            & pl.col("era5_ms").is_not_null()
        )
        .with_columns(((pl.col("era5_ms") / bin_ms).floor() * bin_ms).alias("bin"))
        .group_by(GROUP, "bin")
        .agg(
            pl.len().alias("hours"),
            pl.col("target_capacity_factor").quantile(0.1).alias("q10"),
            pl.col("target_capacity_factor").median().alias("median"),
            pl.col("target_capacity_factor").quantile(0.9).alias("q90"),
        )
        .sort(GROUP, "bin")
    )


def power_curve_fit(frame: pl.DataFrame, bin_ms: float) -> pl.DataFrame:
    """Per group: share of the target's variance explained by ERA5 speed alone.

    The fit is the mean ``target_capacity_factor`` per speed bin (a free-form
    power curve, in sample). R² = 1 − SSE/SST. Also Pearson r of target and
    speed, and r of target and speed cubed, for reference.
    """
    scored = frame.filter(
        pl.col("target_capacity_factor").is_not_null() & pl.col("era5_ms").is_not_null()
    ).with_columns(((pl.col("era5_ms") / bin_ms).floor() * bin_ms).alias("bin"))
    fitted = pl.col("target_capacity_factor").mean().over(GROUP, "bin")
    mean = pl.col("target_capacity_factor").mean().over(GROUP)

    return (
        scored.with_columns(
            (pl.col("target_capacity_factor") - fitted).pow(2).alias("se"),
            (pl.col("target_capacity_factor") - mean).pow(2).alias("st"),
        )
        .group_by(GROUP)
        .agg(
            pl.len().alias("hours"),
            (1 - pl.col("se").sum() / pl.col("st").sum()).alias("r2_binned"),
            pl.corr("target_capacity_factor", "era5_ms").alias("r_speed"),
            pl.col("target_capacity_factor")
            .mean()
            .alias("target_capacity_factor_mean"),
            pl.col("era5_ms").mean().alias("era5_mean_ms"),
        )
        .with_columns(pl.col(GROUP).cast(pl.String))
        .sort("r2_binned")
    )


def null_runs(frame: pl.DataFrame, column: str) -> pl.DataFrame:
    """Runs of consecutive null ``column`` per group: ``group``, ``start``, ``hours``.

    ``frame`` holds active hours sorted by group and time; a missing hour (the
    group inactive) ends a run, as does a change of group.
    """
    is_null = pl.col(column).is_null()
    breaks = (
        (pl.col(GROUP) != pl.col(GROUP).shift(1))
        | ((pl.col(TIME) - pl.col(TIME).shift(1)) != HOUR)
        | (pl.col("null") != pl.col("null").shift(1))
    ).fill_null(True)

    return (
        frame.select(GROUP, TIME, is_null.alias("null"))
        .with_columns(breaks.cum_sum().alias("run"))
        .filter(pl.col("null"))
        .group_by("run")
        .agg(
            pl.col(GROUP).first().cast(pl.String),
            pl.col(TIME).first().alias("start"),
            pl.len().alias("hours"),
        )
        .drop("run")
        .sort(GROUP, "start")
    )


def run_classes(runs: pl.DataFrame, edges: Sequence[tuple[str, int]]) -> pl.DataFrame:
    """Runs and null hours per length class; ``edges`` = (name, max hours), ascending.

    The last class takes every longer run.
    """
    label = pl.lit(edges[-1][0])
    for name, top in reversed(edges[:-1]):
        label = pl.when(pl.col("hours") <= top).then(pl.lit(name)).otherwise(label)
    order = {name: k for k, (name, _) in enumerate(edges)}

    return (
        runs.with_columns(label.alias("class"))
        .group_by("class")
        .agg(pl.len().alias("runs"), pl.col("hours").sum().alias("null_hours"))
        .with_columns(
            (pl.col("null_hours") / pl.col("null_hours").sum()).alias(
                "share_of_null_hours"
            )
        )
        .sort(pl.col("class").replace_strict(order))
    )


def limited_persistence(frame: pl.DataFrame, horizons: Sequence[int]) -> pl.DataFrame:
    """P(limited at t + h | limited at t) and P(limited at t + h | not limited at t).

    ``frame`` sorted by group and time; t + h must be the same group and exactly
    h hours later (no inactive hours between). Limited = ``limited_share`` > 0.
    """
    limited = pl.col("limited_share") > 0
    rows = []
    for h in horizons:
        later = (
            frame.select(
                limited.alias("now"),
                limited.shift(-h).alias("later"),
                (
                    (pl.col(GROUP) == pl.col(GROUP).shift(-h))
                    & ((pl.col(TIME).shift(-h) - pl.col(TIME)) == h * HOUR)
                ).alias("same"),
            )
            .filter(
                pl.col("same")
                & pl.col("now").is_not_null()
                & pl.col("later").is_not_null()
            )
            .group_by("now")
            .agg(
                pl.col("later").mean().alias("p_limited_later"), pl.len().alias("pairs")
            )
        )
        rows.append(later.with_columns(pl.lit(h).alias("horizon_h")))

    return pl.concat(rows).sort("horizon_h", "now")


def share_relations(frame: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """How ``limited_share`` and ``share_present`` relate to the targets (train).

    - ``limited``: training target and main-score coverage by limit class (none,
      part of the group's capacity, all of it).
    - ``partial``: where only part of the published capacity passes the causal
      rules (``share_present`` < 1) and a training target exists, how far the input
      ``input_capacity_factor`` (valid members only) is from it, by
      ``share_present`` class.
    """
    limit_class = (
        pl.when(pl.col("limited_share") == 0)
        .then(pl.lit("none"))
        .when(pl.col("limited_share") < 1)
        .then(pl.lit("part"))
        .otherwise(pl.lit("all"))
    )
    limited = (
        frame.filter(pl.col("limited_share").is_not_null())
        .group_by(limit_class.alias("limit_class"))
        .agg(
            pl.len().alias("hours"),
            pl.col("target_capacity_factor_train")
            .is_not_null()
            .mean()
            .alias("train_target_present"),
            pl.col("target_capacity_factor")
            .is_not_null()
            .mean()
            .alias("main_score_present"),
            pl.col("target_capacity_factor_train")
            .mean()
            .alias("target_capacity_factor_train_mean"),
            pl.col("input_capacity_factor").mean().alias("input_capacity_factor_mean"),
            pl.col("era5_ms").mean().alias("era5_mean_ms"),
        )
        .sort(pl.col("limit_class").replace_strict({"none": 0, "part": 1, "all": 2}))
    )

    present_class = (
        pl.when(pl.col("share_present") >= 1)
        .then(pl.lit("1"))
        .when(pl.col("share_present") >= 0.5)
        .then(pl.lit("[0.5, 1)"))
        .otherwise(pl.lit("< 0.5"))
    )
    gap = pl.col("input_capacity_factor") - pl.col("target_capacity_factor_train")
    partial = (
        frame.filter(
            pl.col("input_capacity_factor").is_not_null()
            & pl.col("target_capacity_factor_train").is_not_null()
        )
        .group_by(present_class.alias("share_present_class"))
        .agg(
            pl.len().alias("hours"),
            gap.mean().alias("input_minus_train_target_mean"),
            gap.abs().mean().alias("input_minus_train_target_mae"),
        )
        .sort("share_present_class")
    )

    return {"limited": limited, "partial": partial}


# --- C16: how alike neighbouring groups are -----------------------------------------


def group_pairs(nodes: pl.DataFrame) -> pl.DataFrame:
    """Every unordered pair of positioned groups and the distance between centres.

    ``nodes`` has ``stable_group``, ``region``, ``latitude`` and ``longitude``
    (decimal degrees; rows without a position are dropped). Columns:
    ``group_a``, ``group_b`` (``group_a < group_b``), ``region_a``, ``region_b``,
    ``distance_km``. Sorted by distance.
    """
    positioned = nodes.filter(pl.col("latitude").is_not_null()).select(
        GROUP, "region", "latitude", "longitude"
    )
    left = positioned.rename(lambda c: f"{c}_a")
    right = positioned.rename(lambda c: f"{c}_b")

    return (
        left.join(right, how="cross")
        .filter(pl.col(f"{GROUP}_a") < pl.col(f"{GROUP}_b"))
        .with_columns(
            haversine_km(
                pl.col("latitude_a"),
                pl.col("longitude_a"),
                pl.col("latitude_b"),
                pl.col("longitude_b"),
            ).alias("distance_km")
        )
        .select(
            pl.col(f"{GROUP}_a").alias("group_a"),
            pl.col(f"{GROUP}_b").alias("group_b"),
            "region_a",
            "region_b",
            "distance_km",
        )
        .sort("distance_km", "group_a", "group_b")
    )


def hourly_matrix(
    frame: pl.DataFrame, column: str, groups: Sequence[str]
) -> np.ndarray:
    """``column`` as a float64 matrix ``[T, N]``: a row per hour, a column per group.

    Rows cover every hour from the first to the last ``time`` in ``frame``, so
    consecutive rows are exactly 1 h apart and ``np.diff`` gives hourly changes.
    Columns follow ``groups``; NaN where a group has no value (inactive or null).
    ``frame`` holds ``stable_group``, ``time`` and ``column``, one row per
    (group, time); at about 27,000 train hours × 152 groups the matrix is ~33 MB.
    """
    values = frame.select(
        pl.col(GROUP).cast(pl.String), TIME, pl.col(column).cast(pl.Float64)
    )
    hours = pl.datetime_range(
        values[TIME].min(), values[TIME].max(), HOUR, eager=True
    ).alias(TIME)
    wide = values.pivot(on=GROUP, index=TIME, values=column)
    missing = [g for g in groups if g not in wide.columns]
    wide = wide.with_columns(pl.lit(None, pl.Float64).alias(g) for g in missing)

    return (
        pl.DataFrame(hours)
        .join(wide, on=TIME, how="left")
        .select(groups)
        .to_numpy()
        .astype(np.float64)
    )


def pairwise_corr(x: np.ndarray, min_count: int) -> np.ndarray:
    """Pearson r ``[N, N]`` of every pair of columns of ``x [T, N]``.

    Each pair uses the rows where both columns are present (pairwise complete),
    as plants join and leave at different dates. NaN where fewer than
    ``min_count`` rows are shared, or a column is constant over them.
    """
    present = (~np.isnan(x)).astype(np.float64)
    values = np.nan_to_num(x)

    count = present.T @ present
    sum_a = values.T @ present  # [i, j]: sum of column i over rows shared with j
    sum_sq_a = (values * values).T @ present
    cross = values.T @ values
    with np.errstate(divide="ignore", invalid="ignore"):
        cov = cross - sum_a * sum_a.T / count
        var_a = sum_sq_a - sum_a**2 / count
        r = cov / np.sqrt(var_a * var_a.T)

    r[count < min_count] = np.nan
    return r


def pair_correlations(
    pairs: pl.DataFrame, correlations: dict[str, np.ndarray], groups: Sequence[str]
) -> pl.DataFrame:
    """``pairs`` (from ``group_pairs``) with one r column per entry of ``correlations``.

    Each matrix is ``[N, N]`` with rows and columns in the order of ``groups``.
    Pairs with a group outside ``groups`` get null.
    """
    index = {g: k for k, g in enumerate(groups)}
    a = np.array([index.get(g, -1) for g in pairs["group_a"]])
    b = np.array([index.get(g, -1) for g in pairs["group_b"]])
    known = (a >= 0) & (b >= 0)

    columns = {}
    for name, matrix in correlations.items():
        r = np.full(pairs.height, np.nan)
        r[known] = matrix[a[known], b[known]]
        columns[name] = pl.Series(name, r).fill_nan(None)

    return pairs.with_columns(**columns)


def correlation_by_distance(
    pairs: pl.DataFrame, columns: Sequence[str], edges_km: Sequence[float]
) -> pl.DataFrame:
    """Pairs and median of each r column per distance band ``[from_km, to_km)``.

    ``edges_km`` ascend strictly, from 0 to ``inf`` or any span; pairs outside
    are dropped. ``band`` is a label such as ``"5–10 km"``; rows are in distance
    order, empty bands left out.
    """
    bands = pl.DataFrame(
        {
            "band_index": range(len(edges_km) - 1),
            "band": [
                f"{lo:g}–{hi:g} km" if np.isfinite(hi) else f"≥ {lo:g} km"
                for lo, hi in zip(edges_km[:-1], edges_km[1:], strict=True)
            ],
            "from_km": edges_km[:-1],
            "to_km": edges_km[1:],
        },
        schema_overrides={
            "band_index": pl.UInt32,
            "from_km": pl.Float64,
            "to_km": pl.Float64,
        },
    )
    inside = pl.col("distance_km").is_between(edges_km[0], edges_km[-1], closed="left")
    # The first and last bins of bin_intervals are open-ended; ``inside`` bounds them.
    index = pl.col("distance_km").bin_intervals(list(edges_km[1:-1]), labels=False)

    return (
        pairs.filter(inside)
        .group_by(index.alias("band_index"))
        .agg(pl.len().alias("pairs"), *(pl.col(c).median() for c in columns))
        .join(bands, on="band_index")
        .sort("band_index")
        .select("band", "from_km", "to_km", "pairs", *columns)
    )


def linked_components(
    groups: Sequence[str], pairs: pl.DataFrame, max_km: float
) -> pl.DataFrame:
    """Groups linked by chains of pairs closer than ``max_km`` (single linkage).

    Columns ``stable_group``, ``component`` (an integer label). A group with no
    neighbour that close is its own component.
    """
    parent = {g: g for g in groups}

    def root(g: str) -> str:
        while parent[g] != g:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g

    close = pairs.filter(pl.col("distance_km") < max_km)
    for a, b in close.select("group_a", "group_b").iter_rows():
        if a in parent and b in parent:
            parent[root(a)] = root(b)

    roots = [root(g) for g in groups]
    labels = {r: k for k, r in enumerate(dict.fromkeys(roots))}
    return pl.DataFrame({GROUP: list(groups), "component": [labels[r] for r in roots]})
