"""Queries for ``11_plant_wind_check``: is a plant's low ERA5 agreement its site or
its sensor?

A plant's own output is the third witness. On hours its output is not limited,
output follows the wind the turbines feel. A sound anemometer at a site ERA5's 28 km
cell represents poorly should still explain the output well; a faulty one should not,
and ERA5 (with no site detail) should then explain the output *better* than the
plant's own sensor.

Everything is per plant and hour, from the bronze plant detail, read one **local**
month at a time: a local month holds whole hours (an hour is two half-hours starting
at :00 and :30 local) and its bounds are the clock D-020's splits are stated in. Only
sums and per-month statistics are kept, so no step groups a large table by (entity,
time) beyond one month (D-031).

Power-curve fit: output (MW) is averaged per 1 m/s wind bin, a free-form curve fitted
in sample; R² = 1 − SSE/SST. Bin sums add across months, so the train R² is exact
without holding the train hours.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

import polars as pl

from scripts.bronze.build import META_FILENAME as BRONZE_META_FILENAME
from scripts.eda.silver import era5_speed, hour_of_half_hour, scan, split_of
from scripts.silver.build import META_FILENAME, LayerReader, build_all
from scripts.silver.config import SilverConfig
from scripts.silver.nodes import CONJUNTO, DETAIL, GROUP, NODE, ONS_TIME, PLANT, node_of
from scripts.silver.tables import TABLES
from scripts.silver.target import (
    UNEXPLAINED_ZERO,
    valid_wind_reading,
    zero_output_cause,
)
from scripts.silver.time import (
    HALF_HOUR,
    HOUR,
    ONS_TIME_ZONE,
    TIME,
    Window,
    local_to_utc,
    ons_interval_end,
)
from scripts.utils.paths import DataPaths

logger = logging.getLogger(__name__)

GEN = "val_geracaoverificada"
WIND = "val_ventoverificado"
RESTRICTED = "flg_geracaorestrita"
WIND_ORIGIN = "nom_origemvento"
# ONS takes the wind either from its own supervision system or from the agent (the
# plant's owner); a sensor fault could sit on either path.
AGENT_ORIGIN = "Agente"
DETAIL_COLUMNS = (
    PLANT,
    CONJUNTO,
    ONS_TIME,
    WIND,
    "flg_dadoventoinvalido",
    GEN,
    RESTRICTED,
    WIND_ORIGIN,
)

# Power-curve bins: 1 m/s resolves the steep part of a power curve (output roughly
# triples from 5 to 8 m/s); readings above the top edge share one bin, since rated
# output is flat there and few hours reach it.
WIND_BIN_MS = 1.0
TOP_BIN_MS = 20.0
SOURCES = ("measured", "era5")
MONTH = "month"
MONTH_KEYS = (PLANT, NODE, GROUP, MONTH, "split")
PLANT_KEYS = (PLANT, NODE, GROUP)

# A plant-month needs this many paired unlimited hours for its R²: with up to 21
# bins fitted in sample, pure noise scores about bins / hours, so 240 hours (ten
# days) keep that inflation under 0.1.
MIN_MONTH_HOURS = 240
# Over a split, as in ``08`` §4 (``MIN_PLANT_PAIRS``): about a month of hours.
MIN_PLANT_HOURS = 720
# Output that varies less than this (MW, standard deviation over the hours fitted) is
# stuck, not weather-driven: R² is undefined there, and the sums lose it to rounding
# (a month at one exact value gave R² 1.24).
MIN_OUTPUT_SD_MW = 0.1


# --- reading ------------------------------------------------------------------


def local_months(config: SilverConfig) -> list[tuple[datetime, datetime]]:
    """``[start, end)`` of each local (ONS clock) month of the study period."""
    starts = pl.datetime_range(
        config.study_start_local, config.study_end_local, "1mo", eager=True
    ).to_list()
    return list(zip(starts[:-1], starts[1:], strict=True))


def month_labels(start: datetime, end: datetime) -> Window:
    """Silver hour labels (UTC, interval end) of the hours starting in local
    ``[start, end)``."""
    return Window(local_to_utc(start) + HOUR, local_to_utc(end) + HOUR)


def local_month(col: str = TIME) -> pl.Expr:
    """Local month (first day, a date) of the interval that ends at ``col``."""
    return (
        (pl.col(col) - HOUR)
        .dt.convert_time_zone(ONS_TIME_ZONE)
        .dt.truncate("1mo")
        .dt.date()
        .alias(MONTH)
    )


def plant_hours(detail: pl.LazyFrame, config: SilverConfig) -> pl.LazyFrame:
    """Per plant and hour: output and measured wind on **unlimited** hours.

    ``detail``: bronze plant detail with :data:`DETAIL_COLUMNS`. An hour is kept
    only when both its half-hours exist, neither is limited
    (``flg_geracaorestrita == 0``) and both have output, so curtailment does not
    cut the wind–output link. Returns ``id_ons``, ``node``, ``time`` (UTC, end of
    the hour), ``output_mw`` (mean, negatives set to 0 as in D-032), ``wind_ms``
    (mean of the readings that pass :func:`valid_wind_reading`; null if none does.
    Silver's ``faulty_wind_spans`` are **not** left out: this check is how they are
    found), ``wind_readings`` (0–2) and ``agent_share`` (share of
    half-hours whose wind comes from the plant's owner).
    """
    aliases = dict(config.node_aliases)
    end = ons_interval_end(ONS_TIME, HALF_HOUR)
    wind_ok = valid_wind_reading(config)

    hours = (
        detail.with_columns(
            node_of(pl.col(PLANT), pl.col(CONJUNTO)).replace(aliases).alias(NODE),
            hour_of_half_hour(end).alias(TIME),
        )
        .group_by(PLANT, NODE, TIME)
        .agg(
            pl.col(ONS_TIME).n_unique().alias("halfhours"),
            (pl.col(RESTRICTED) == 0).fill_null(False).all().alias("unlimited"),
            pl.col(GEN).is_not_null().all().alias("output_complete"),
            pl.col(GEN).mean().clip(lower_bound=0).alias("output_mw"),
            pl.col(WIND).filter(wind_ok).mean().alias("wind_ms"),
            wind_ok.sum().cast(pl.UInt8).alias("wind_readings"),
            (pl.col(WIND_ORIGIN) == AGENT_ORIGIN).mean().alias("agent_share"),
        )
    )
    whole_hour = pl.col("halfhours") == 2

    return hours.filter(
        whole_hour & pl.col("unlimited") & pl.col("output_complete")
    ).drop("halfhours", "unlimited", "output_complete")


def with_era5(
    hours: pl.DataFrame, members: pl.DataFrame, era5: pl.DataFrame
) -> pl.DataFrame:
    """Add the group, ERA5 100 m speed at its centre (m/s), local month and split.

    ``hours``: :func:`plant_hours`. ``members``: ``node`` → ``stable_group``.
    ``era5``: ``stable_group``, ``time``, ``u100``, ``v100``. Lag 0: the measured
    hourly mean ends at ``time``, and D-038 found r equal at t and t − 1 h.
    """
    speed = era5_speed().alias("era5_ms")

    return (
        hours.join(members, on=NODE, how="inner")
        .join(era5.select(GROUP, TIME, speed), on=[GROUP, TIME], how="left")
        .with_columns(local_month(), split_of())
    )


# --- per-month summaries --------------------------------------------------------


def wind_bin(col: str) -> pl.Expr:
    """Lower edge index of the speed bin (``WIND_BIN_MS`` wide, top bin open)."""
    return (pl.col(col).clip(0, TOP_BIN_MS) / WIND_BIN_MS).floor().cast(pl.Int16)


def paired(pairs: pl.DataFrame) -> pl.DataFrame:
    """Hours with both a valid measured wind and an ERA5 speed: the same hours
    for both fits."""
    return pairs.filter(
        pl.col("wind_ms").is_not_null() & pl.col("era5_ms").is_not_null()
    )


def bin_sums(pairs: pl.DataFrame) -> pl.DataFrame:
    """Per plant-month, source and speed bin: ``n``, ``sy``, ``syy`` of output (MW).

    ``source`` is ``measured`` (the plant's wind) or ``era5``. Sums add across
    months, so :func:`binned_r2` pools any set of months exactly.
    """
    both = paired(pairs)
    out = []
    for source, col in zip(SOURCES, ("wind_ms", "era5_ms"), strict=True):
        out.append(
            both.group_by(*MONTH_KEYS, wind_bin(col).alias("bin"))
            .agg(
                pl.len().alias("n"),
                pl.col("output_mw").sum().alias("sy"),
                pl.col("output_mw").pow(2).sum().alias("syy"),
            )
            .with_columns(pl.lit(source).alias("source"))
        )
    return pl.concat(out)


def month_stats(pairs: pl.DataFrame) -> pl.DataFrame:
    """Per plant-month: hours, rank correlations and wind sums.

    - ``hours_unlimited``: whole unlimited hours with output; ``hours_paired``:
      those with valid measured wind and ERA5 (the hours every statistic uses).
    - ``rho_measured`` / ``rho_era5``: Spearman of output with measured wind / ERA5
      speed (null if either is constant).
    - ``r_wind``: Pearson of measured wind with ERA5 speed on the same hours.
    - ``s_wind``, ``ss_wind``, ``s_era5``, ``s_output``: sums (m/s, (m/s)², m/s, MW)
      from which :func:`pooled_wind` rebuilds means and spreads over any months.
    - ``agent_share``: share of half-hours whose wind is the owner's.
    """
    totals = pairs.group_by(MONTH_KEYS).agg(pl.len().alias("hours_unlimited"))
    stats = (
        paired(pairs)
        .group_by(MONTH_KEYS)
        .agg(
            pl.len().alias("hours_paired"),
            pl.corr("output_mw", "wind_ms", method="spearman").alias("rho_measured"),
            pl.corr("output_mw", "era5_ms", method="spearman").alias("rho_era5"),
            pl.corr("wind_ms", "era5_ms").alias("r_wind"),
            pl.col("wind_ms").sum().alias("s_wind"),
            pl.col("wind_ms").pow(2).sum().alias("ss_wind"),
            pl.col("era5_ms").sum().alias("s_era5"),
            pl.col("output_mw").sum().alias("s_output"),
            pl.col("agent_share").mean(),
        )
        .with_columns(pl.col("rho_measured", "rho_era5", "r_wind").fill_nan(None))
    )

    return totals.join(stats, on=MONTH_KEYS, how="left").with_columns(
        pl.col("hours_paired").fill_null(0)
    )


def collect_months(
    paths: DataPaths, config: SilverConfig | None = None
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """:func:`bin_sums` and :func:`month_stats` over every local month of the study.

    Each month reads its slice of the bronze plant detail (about 1.4M half-hours)
    and keeps only sums. Validation and test months are collected too, but the
    notebook uses them only as labelled quality checks (D-031).
    """
    config = config or SilverConfig()
    detail = LayerReader(paths).bronze(DETAIL, DETAIL_COLUMNS)
    members = scan(paths, "node_members", [NODE, GROUP]).collect()
    era5 = scan(paths, "node_weather_hour", [GROUP, TIME, "u100", "v100"])

    sums, stats = [], []
    for start, end in local_months(config):
        hours = plant_hours(
            detail.filter(pl.col(ONS_TIME).is_between(start, end, closed="left")),
            config,
        ).collect(engine="streaming")
        weather = era5.filter(month_labels(start, end).contains()).collect(
            engine="streaming"
        )
        pairs = with_era5(hours, members, weather)
        sums.append(bin_sums(pairs))
        stats.append(month_stats(pairs))
        logger.debug(
            "plant wind: %s, %d unlimited plant-hours", start.date(), len(pairs)
        )

    sums_all, stats_all = pl.concat(sums), pl.concat(stats)
    logger.info(
        "plant wind: %d plant-months, %d unlimited plant-hours, %d paired",
        stats_all.height,
        stats_all["hours_unlimited"].sum(),
        stats_all["hours_paired"].sum(),
    )
    return sums_all, stats_all


# --- fits and pooled statistics --------------------------------------------------


def binned_r2(sums: pl.DataFrame, by: Sequence[str]) -> pl.DataFrame:
    """Per ``by``: in-sample R² of output on each source's binned power curve.

    ``sums``: :func:`bin_sums`. Bins are pooled over the months in ``sums`` first,
    so one curve per ``by`` key. R² = 1 − SSE/SST, SSE the within-bin sum of
    squares (each bin's clipped at 0 against rounding); null where output's
    standard deviation is under :data:`MIN_OUTPUT_SD_MW`. Returns ``by``, ``hours``,
    ``r2_measured``, ``r2_era5``, ``bins_measured``, ``bins_era5``.
    """
    n, sy, syy = pl.col("n"), pl.col("sy"), pl.col("syy")
    per_bin = (
        sums.group_by(*by, "source", "bin")
        .agg(n.sum(), sy.sum(), syy.sum())
        .with_columns((syy - sy.pow(2) / n).clip(lower_bound=0).alias("sse"))
    )
    per_source = (
        per_bin.group_by(*by, "source")
        .agg(n.sum(), sy.sum(), syy.sum(), pl.col("sse").sum(), pl.len().alias("bins"))
        .with_columns((syy - sy.pow(2) / n).alias("sst"))
        .with_columns(
            pl.when(pl.col("sst") / n >= MIN_OUTPUT_SD_MW**2)
            .then(1 - pl.col("sse") / pl.col("sst"))
            .alias("r2")
        )
    )

    def pick(column: str, source: str) -> pl.Expr:
        return pl.col(column).filter(pl.col("source") == source).first()

    return (
        per_source.group_by(by)
        .agg(
            pick("n", SOURCES[0]).alias("hours"),
            *(pick("r2", s).alias(f"r2_{s}") for s in SOURCES),
            *(pick("bins", s).alias(f"bins_{s}") for s in SOURCES),
        )
        .sort(by)
    )


def pooled_wind(stats: pl.DataFrame, by: Sequence[str]) -> pl.DataFrame:
    """Per ``by``: paired hours, measured and ERA5 mean speed (m/s), measured wind
    standard deviation (m/s) and bias (ERA5 − measured, m/s), from
    :func:`month_stats` sums."""
    n = pl.col("hours_paired")
    return (
        stats.group_by(by)
        .agg(
            n.sum(),
            pl.col("hours_unlimited").sum(),
            pl.col("s_wind", "ss_wind", "s_era5", "s_output").sum(),
            # Hours-weighted: a month with more readings says more.
            ((pl.col("agent_share") * n).sum() / n.sum()).alias("agent_share"),
        )
        .with_columns(
            (pl.col("s_wind") / n).alias("wind_mean_ms"),
            (pl.col("s_era5") / n).alias("era5_mean_ms"),
            (pl.col("s_output") / n).alias("output_mean_mw"),
        )
        .with_columns(
            (pl.col("ss_wind") / n - pl.col("wind_mean_ms").pow(2))
            .clip(lower_bound=0)
            .sqrt()
            .alias("wind_sd_ms"),
            (pl.col("era5_mean_ms") - pl.col("wind_mean_ms")).alias("bias_ms"),
        )
        .drop("s_wind", "ss_wind", "s_era5", "s_output")
        .sort(by)
    )


def plant_table(
    sums: pl.DataFrame, stats: pl.DataFrame, by: Sequence[str]
) -> pl.DataFrame:
    """:func:`binned_r2` and :func:`pooled_wind` joined per ``by``, with the gap
    ``r2_gap = r2_measured − r2_era5`` (how much the plant's own wind beats ERA5)."""
    return (
        binned_r2(sums, by)
        .join(pooled_wind(stats, by), on=list(by), how="full", coalesce=True)
        .with_columns((pl.col("r2_measured") - pl.col("r2_era5")).alias("r2_gap"))
        .sort(by)
    )


# --- classification ---------------------------------------------------------------

FINE, SITE, FAULTY, UNEXPLAINED = "fine", "site effect", "faulty sensor", "unexplained"
CLASSES = (FINE, SITE, FAULTY, UNEXPLAINED)


@dataclass(frozen=True)
class Thresholds:
    """Cut-offs on the in-sample binned R² (unitless) and on the measured wind's
    spread (m/s). Defaults are set in ``11_plant_wind_check`` from train only."""

    measured_good: float
    era5_good: float
    fault_margin: float
    min_wind_sd_ms: float


def classify(t: Thresholds) -> pl.Expr:
    """Class of a plant (or plant-month) from ``r2_measured``, ``r2_era5`` and
    ``wind_sd_ms``.

    Order matters. A constant reading is a dead sensor whatever the fits say. A
    plant's own anemometer, a few metres from its rotors, should explain its
    output far better than a 28 km reanalysis; where it explains it poorly *and*
    ERA5 does better by ``fault_margin``, the sensor is the suspect. Otherwise a
    good own fit is ``fine`` or a ``site effect`` (ERA5 poor); a poor own fit with
    ERA5 no better is ``unexplained`` (output itself erratic: availability,
    undeclared limits).
    """
    measured, era5 = pl.col("r2_measured"), pl.col("r2_era5")
    measured_ok = measured >= t.measured_good

    return (
        pl.when(pl.col("wind_sd_ms") < t.min_wind_sd_ms)
        .then(pl.lit(FAULTY))
        .when(~measured_ok & (era5 - measured > t.fault_margin))
        .then(pl.lit(FAULTY))
        .when(measured_ok & (era5 >= t.era5_good))
        .then(pl.lit(FINE))
        .when(measured_ok)
        .then(pl.lit(SITE))
        .when(measured.is_not_null())
        .then(pl.lit(UNEXPLAINED))
        .alias("class")
    )


def sensitivity(table: pl.DataFrame, grid: Iterable[Thresholds]) -> pl.DataFrame:
    """Rows of ``table`` per class under each set of thresholds (one row per set)."""
    rows = []
    for t in grid:
        counts = table.select(classify(t)).to_series().value_counts()
        found = dict(zip(counts["class"], counts["count"], strict=True))
        rows.append(
            {
                "measured_good": t.measured_good,
                "era5_good": t.era5_good,
                "fault_margin": t.fault_margin,
            }
            | {c: found.get(c, 0) for c in CLASSES}
        )
    return pl.DataFrame(rows)


# --- impact of a faulty plant's wind on the training target (train only) ----------


def plant_halfhours(detail: pl.LazyFrame, config: SilverConfig) -> pl.LazyFrame:
    """Per plant, ONS node and half-hour (``time``, UTC end): what its wind adds to
    the node's sums in ``ons_node_halfhour``.

    ``flag_ok``: ONS's flag says valid (``flg_dadoventoinvalido == 0``), which is
    what D-022's training value requires on a limited half-hour. ``wind_sum_ms``
    and ``wind_readings``: its readings that pass :func:`valid_wind_reading`, as
    summed into the node's mean wind by a silver built without
    ``faulty_wind_spans`` (duplicated rows count twice there, so here too).
    """
    aliases = dict(config.node_aliases)
    wind_ok = valid_wind_reading(config)

    return (
        detail.with_columns(
            node_of(pl.col(PLANT), pl.col(CONJUNTO)).replace(aliases).alias(NODE),
            ons_interval_end(ONS_TIME, HALF_HOUR).alias(TIME),
        )
        .group_by(PLANT, NODE, TIME)
        .agg(
            (pl.col("flg_dadoventoinvalido") == 0)
            .fill_null(False)
            .any()
            .alias("flag_ok"),
            pl.col(WIND).filter(wind_ok).sum().alias("wind_sum_ms"),
            wind_ok.sum().cast(pl.UInt32).alias("wind_readings"),
        )
        .with_columns(hour_of_half_hour(TIME).alias("hour"))
        .with_columns(local_month("hour"))
    )


def impact_hours(
    plants: pl.DataFrame,
    node_halfhours: pl.DataFrame,
    node_hours: pl.DataFrame,
    cut_in_ms: float,
) -> pl.DataFrame:
    """Per ONS node-hour: does its target depend on the removed plants' wind?

    ``plants``: :func:`plant_halfhours` rows of the plant-months whose wind would
    be marked invalid. ``node_halfhours``: ``ons_node_halfhour`` (``node``,
    ``time``, ``limited``, ``wind_sum_ms``, ``wind_readings``). ``node_hours``:
    ``ons_node_hour`` (``node``, ``time``, ``row_present``, ``generation_mw``,
    ``curtailment_known``, ``limited_halfhours``, ``limit_mw``, ``wind_ms``,
    ``train_generation_mw``, ``zero_without_cause``) of the same nodes.

    Returns one row per node-hour where a removed plant has a row, with:
    - ``estimate_depends``: a limited half-hour where the plant's wind is flagged
      valid, and the hour has a training value (D-022 applies the plant's curve
      to that wind; marked invalid, the value would become null);
    - ``zero_hour``: published output is 0;
    - ``zero_before`` / ``zero_after``: D-032's zero-without-cause verdict with
      the node's wind as silver computed it / without the removed plants;
    - ``zero_reconstructed``: the verdict recomputed from the stored wind, which
      should equal the stored flag (a check of this reconstruction).
    """
    removed = (
        plants.group_by(NODE, TIME)
        .agg(
            pl.col("flag_ok").any(),
            pl.col("wind_sum_ms").sum().alias("removed_sum_ms"),
            pl.col("wind_readings").sum().alias("removed_readings"),
        )
        .join(node_halfhours, on=[NODE, TIME], how="left")
        .with_columns(hour_of_half_hour(TIME).alias("hour"))
    )
    # Other half-hours of the same hours: the node's wind there is unchanged.
    hours_touched = removed.select(NODE, "hour").unique()
    rest = (
        node_halfhours.with_columns(hour_of_half_hour(TIME).alias("hour"))
        .join(hours_touched, on=[NODE, "hour"], how="semi")
        .join(removed.select(NODE, TIME), on=[NODE, TIME], how="anti")
    )
    halves = pl.concat(
        [
            removed.select(
                NODE,
                "hour",
                "flag_ok",
                "limited",
                "wind_sum_ms",
                "wind_readings",
                "removed_sum_ms",
                "removed_readings",
            ),
            rest.select(
                NODE,
                "hour",
                pl.lit(False).alias("flag_ok"),
                "limited",
                "wind_sum_ms",
                "wind_readings",
                pl.lit(0.0).alias("removed_sum_ms"),
                pl.lit(0, dtype=pl.UInt32).alias("removed_readings"),
            ),
        ],
        how="vertical_relaxed",
    )
    per_hour = halves.group_by(NODE, "hour").agg(
        (pl.col("flag_ok") & pl.col("limited").fill_null(False)).any().alias("depends"),
        (pl.col("wind_sum_ms").sum() - pl.col("removed_sum_ms").sum()).alias(
            "sum_after"
        ),
        (
            pl.col("wind_readings").sum().cast(pl.Int64)
            - pl.col("removed_readings").sum().cast(pl.Int64)
        ).alias("readings_after"),
    )

    limited_any = pl.when(pl.col("curtailment_known")).then(
        pl.col("limited_halfhours") > 0
    )
    unexplained = zero_output_cause(cut_in_ms).is_in(UNEXPLAINED_ZERO)
    zero = pl.col("row_present") & (pl.col("generation_mw") == 0)
    wind_after = (
        pl.when(pl.col("readings_after") > 0)
        .then(pl.col("sum_after") / pl.col("readings_after"))
        .alias("wind_ms")
    )

    joined = (
        node_hours.join(per_hour.rename({"hour": TIME}), on=[NODE, TIME], how="inner")
        .with_columns(limited_any.alias("limited_any"))
        .with_columns(
            (
                pl.col("depends")
                & (pl.col("limited_halfhours") > 0)
                & pl.col("train_generation_mw").is_not_null()
            )
            .fill_null(False)
            .alias("estimate_depends"),
            zero.fill_null(False).alias("zero_hour"),
            (zero & pl.col("zero_without_cause")).fill_null(False).alias("zero_before"),
            (zero & unexplained).fill_null(False).alias("zero_reconstructed"),
        )
    )
    after = joined.with_columns(wind_after).select(
        NODE, TIME, (zero & unexplained).fill_null(False).alias("zero_after")
    )

    return joined.join(after, on=[NODE, TIME]).select(
        NODE,
        TIME,
        "estimate_depends",
        "zero_hour",
        "zero_before",
        "zero_after",
        "zero_reconstructed",
    )


# What :func:`faulty_impact` and :func:`train_target_totals` read, in build order.
UNFILTERED_TABLES = ("node_members", "ons_node_halfhour", "ons_node_hour")


def build_unfiltered_silver(paths: DataPaths, root: Path) -> DataPaths:
    """Build :data:`UNFILTERED_TABLES` with ``faulty_wind_spans=()`` under ``root``,
    reading the bronze of ``paths``, and return that root's paths.

    The impact of the faulty plants' wind can only be measured against silver that
    still holds it. A separate root keeps the pipeline's own silver untouched;
    tables already up to date there are skipped.
    """
    unfiltered = DataPaths(root)
    root.mkdir(parents=True, exist_ok=True)
    if not unfiltered.bronze.exists():
        unfiltered.bronze.symlink_to(paths.bronze.resolve(), target_is_directory=True)

    config = replace(SilverConfig(), faulty_wind_spans=())
    build_all(TABLES, unfiltered, config, UNFILTERED_TABLES)

    return unfiltered


def require_unfiltered_wind(paths: DataPaths) -> None:
    """Raise if ``ons_node_halfhour`` already leaves out ``faulty_wind_spans``:
    :func:`impact_hours` subtracts the faulty plants' wind from its sums, which
    would then remove it twice."""
    meta = paths.silver / "ons_node_halfhour" / META_FILENAME
    spans = json.loads(meta.read_text())["config"].get("faulty_wind_spans")
    if spans:
        raise ValueError(
            f"silver at {paths.silver} was built without the faulty plants' wind "
            f"({len(spans)} faulty_wind_spans); measure the impact on the silver "
            "that build_unfiltered_silver returns"
        )


def faulty_impact(
    paths: DataPaths,
    faulty: pl.DataFrame,
    end: datetime,
    config: SilverConfig | None = None,
) -> pl.DataFrame:
    """:func:`impact_hours` for the plant-months in ``faulty`` (``id_ons``,
    ``node``, ``month``) with hour labels up to ``end`` (UTC, the train end).

    Reads only the listed plants and their nodes, so it stays small. Silver must
    have been built with ``faulty_wind_spans=()`` (:func:`build_unfiltered_silver`).
    """
    require_unfiltered_wind(paths)
    config = config or SilverConfig()
    reader = LayerReader(paths)
    plants = faulty[PLANT].unique().to_list()
    nodes = faulty[NODE].unique().to_list()

    halfhours = (
        plant_halfhours(
            reader.bronze(DETAIL, DETAIL_COLUMNS).filter(pl.col(PLANT).is_in(plants)),
            config,
        )
        .filter(pl.col("hour") <= end)
        .collect(engine="streaming")
        .join(faulty.select(PLANT, NODE, MONTH), on=[PLANT, NODE, MONTH], how="semi")
    )
    node_halfhours = (
        reader.silver(
            "ons_node_halfhour", [NODE, TIME, "limited", "wind_sum_ms", "wind_readings"]
        )
        .filter(pl.col(NODE).is_in(nodes) & (pl.col(TIME) <= end + HALF_HOUR))
        .collect(engine="streaming")
    )
    node_hours = (
        reader.silver(
            "ons_node_hour",
            [
                NODE,
                TIME,
                "row_present",
                "generation_mw",
                "curtailment_known",
                "limited_halfhours",
                "limit_mw",
                "wind_ms",
                "train_generation_mw",
                "zero_without_cause",
            ],
        )
        .filter(pl.col(NODE).is_in(nodes) & (pl.col(TIME) <= end))
        .collect(engine="streaming")
    )
    logger.info(
        "faulty impact: %d plant half-hours, %d node half-hours, %d node-hours",
        halfhours.height,
        node_halfhours.height,
        node_hours.height,
    )

    return impact_hours(halfhours, node_halfhours, node_hours, config.cut_in_ms)


def train_target_totals(paths: DataPaths, end: datetime) -> dict[str, int]:
    """Train ONS node-hours: limited with a training value, and zero-output hours
    (and those D-032 masks as zero without cause), for scale.

    Like :func:`faulty_impact`, needs silver built without ``faulty_wind_spans``.
    """
    require_unfiltered_wind(paths)
    frame = (
        LayerReader(paths)
        .silver(
            "ons_node_hour",
            [
                TIME,
                "row_present",
                "generation_mw",
                "limited_halfhours",
                "train_generation_mw",
                "zero_without_cause",
            ],
        )
        .filter(pl.col(TIME) <= end)
        .select(
            (
                (pl.col("limited_halfhours") > 0)
                & pl.col("train_generation_mw").is_not_null()
            )
            .sum()
            .alias("limited_with_training_value"),
            (pl.col("row_present") & (pl.col("generation_mw") == 0))
            .sum()
            .alias("zero_hours"),
            pl.col("zero_without_cause").sum().alias("zero_without_cause"),
        )
        .collect(engine="streaming")
    )
    return {k: int(v) for k, v in frame.row(0, named=True).items()}


def bronze_provenance(paths: DataPaths) -> dict[str, str | int]:
    """Rows, fingerprint and build time of the bronze plant detail, and the range
    of its raw files' modification times (the closest record of when ONS's files
    were downloaded; no download manifest exists)."""
    meta = paths.bronze / DETAIL / BRONZE_META_FILENAME
    data = json.loads(meta.read_text())
    modified = sorted(p["raw_modified_utc"] for p in data["parts"])

    return {
        "table": DETAIL,
        "rows": data["rows"],
        "fingerprint": data["fingerprint"],
        "built_at_utc": data["built_at_utc"],
        "raw_files": len(modified),
        "raw_modified_first_utc": modified[0],
        "raw_modified_last_utc": modified[-1],
    }
