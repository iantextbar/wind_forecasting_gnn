"""Health profile of each bronze source: columns, coverage, grid gaps, duplicates.

Command line: ``uv run python -m scripts.eda.profile [--source NAME ...]``. Writes
``<data root>/profiles/bronze/<source>.{json,md}`` and an ``index.md``.

Bronze reports, silver decides (D-028): the profile only describes. Memory stays
bounded on a 3 GB machine because time-ordered sources are read one part at a time
(parts never share an instant, D-028) and only the columns each step needs are
loaded. Static sources are small and read whole.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl

from scripts.bronze.specs import SOURCES, SourceSpec
from scripts.eda.bronze import BRONZE_META_FILE
from scripts.utils.log import new_log_file, setup_logging
from scripts.utils.paths import DATA_ROOT_ENV_VAR, DataPaths, resolve_log_root

logger = logging.getLogger(__name__)

LOG_STEP = "eda/bronze_profile"
LAYER = "bronze"
HOUR = timedelta(hours=1)
HALF_HOUR = timedelta(minutes=30)

# Distinct values kept per column. Enough for codes, flags and plant ids (about a
# thousand plants); above it only a lower bound is reported, so memory stays small.
MAX_TRACKED_VALUES = 1000
TOP_VALUES = 10
TOP_ENTITIES = 15

# Upper edges of the gap-length classes. 1 h: a single missing hour; 3 h: short
# enough for a causal fill; 24 h: within a day; 168 h: within one model input
# window (D-007); longer gaps are structural (renamed node, long outage).
GAP_EDGES = (
    timedelta(hours=1),
    timedelta(hours=3),
    timedelta(hours=24),
    timedelta(hours=168),
)


@dataclass(frozen=True)
class Grid:
    """A regular time grid on which each entity should have one row per step."""

    step: timedelta
    instant: pl.Expr


@dataclass(frozen=True)
class ProfileConfig:
    """How to profile one source, beyond what its bronze spec says.

    ``row_filter`` keeps the rows the project uses (wind plants in mixed tables);
    ``entity`` is the column naming a series (plant, node, station).
    """

    row_filter: pl.Expr | None = None
    row_filter_label: str = ""
    entity: str | None = None
    grid: Grid | None = None


_DIN = pl.col("din_instante")
PROFILES: dict[str, ProfileConfig] = {
    "fator_capacidade_geracao_eolica_solar": ProfileConfig(
        row_filter=pl.col("nom_tipousina") == "Eólica",
        row_filter_label="wind plants (nom_tipousina = 'Eólica')",
        entity="id_ons",
        grid=Grid(HOUR, _DIN),
    ),
    "geracao_usina_horaria": ProfileConfig(
        row_filter=pl.col("nom_tipousina") == "EOLIELÉTRICA",
        row_filter_label="wind plants (nom_tipousina = 'EOLIELÉTRICA')",
        entity="id_ons",
        grid=Grid(HOUR, _DIN),
    ),
    "constrained_off_eolica_detalhamento_usina": ProfileConfig(
        entity="id_ons", grid=Grid(HALF_HOUR, _DIN)
    ),
    "constrained_off_eolica_usina_conjunto": ProfileConfig(
        entity="id_ons", grid=Grid(HALF_HOUR, _DIN)
    ),
    "constrained_off_eolica_intra_semihora": ProfileConfig(entity="id_ons"),
    "disponibilidade_usina": ProfileConfig(entity="id_ons", grid=Grid(HOUR, _DIN)),
    "previsao_vs_programado_eolica_solar": ProfileConfig(entity="cod_usinapdp"),
    "inmet_horario": ProfileConfig(
        entity="codigo_wmo",
        grid=Grid(HOUR, pl.col("data").dt.combine(pl.col("hora_utc"))),
    ),
    "inmet_estacoes": ProfileConfig(entity="codigo_wmo"),
}


# --- Accumulators -----------------------------------------------------------------


@dataclass
class ColumnStats:
    """Statistics of one column, merged part by part."""

    dtype: str
    nulls: int = 0
    nans: int = 0
    non_null: int = 0
    total: float = 0.0
    zeros: int = 0
    negatives: int = 0
    minimum: object = None
    maximum: object = None
    values: Counter = field(default_factory=Counter)
    overflow: bool = False
    distinct_lower_bound: int = 0

    def merge_extremes(self, low: object, high: object) -> None:
        if low is not None and (self.minimum is None or low < self.minimum):
            self.minimum = low
        if high is not None and (self.maximum is None or high > self.maximum):
            self.maximum = high

    def add_values(self, counts: pl.DataFrame, column: str) -> None:
        """Add one part's value counts, or give up once too many are distinct."""
        if self.overflow:
            return
        for value, count in counts.iter_rows():
            if value is not None:
                self.values[value] += count
        if len(self.values) > MAX_TRACKED_VALUES:
            self.overflow = True
            self.distinct_lower_bound = len(self.values)
            self.values = Counter()
            logger.debug("%s: over %d distinct values", column, MAX_TRACKED_VALUES)

    @property
    def distinct(self) -> str:
        if self.overflow:
            return f">{self.distinct_lower_bound}" if self.distinct_lower_bound else ""
        return str(len(self.values))


@dataclass
class EntitySpan:
    """One entity's presence on its grid, merged part by part."""

    first: datetime
    last: datetime
    present: int = 0
    missing: timedelta = timedelta(0)
    longest_gap: timedelta = timedelta(0)


@dataclass
class GridAccumulator:
    """Gaps inside each entity's span (first to last row) on a regular grid.

    Absence before an entity's first row or after its last is not a gap: the
    entity did not exist yet, or no longer did.
    """

    step: timedelta
    spans: dict[str, EntitySpan] = field(default_factory=dict)
    gap_counts: Counter = field(default_factory=Counter)
    gap_missing: Counter = field(default_factory=Counter)

    def add_gap(self, entity: str, gap: timedelta) -> None:
        """``gap``: time between two consecutive rows, longer than one step."""
        missing = gap - self.step
        label = gap_class(missing)
        self.gap_counts[label] += 1
        self.gap_missing[label] += missing // self.step
        span = self.spans[entity]
        span.missing += missing
        span.longest_gap = max(span.longest_gap, missing)

    def add_part(self, frame: pl.DataFrame, entity: str) -> None:
        """``frame``: distinct (entity, ``_t``) rows of one part, sorted."""
        firsts = frame.group_by(entity, maintain_order=True).agg(
            pl.col("_t").first().alias("first"),
            pl.col("_t").last().alias("last"),
            pl.len().alias("present"),
        )
        for name, first, last, present in firsts.iter_rows():
            span = self.spans.get(name)
            if span is None:
                self.spans[name] = EntitySpan(first, last, present)
                continue
            # A gap can straddle two parts: compare with the previous part's last row.
            if first - span.last > self.step:
                self.add_gap(name, first - span.last)
            span.last = last
            span.present += present

        gaps = frame.with_columns(pl.col("_t").diff().over(entity).alias("gap")).filter(
            pl.col("gap") > self.step
        )
        for name, gap in gaps.select(entity, "gap").iter_rows():
            self.add_gap(name, gap)


def gap_class(missing: timedelta) -> str:
    """Label of the class a gap of ``missing`` time falls into."""
    for edge in GAP_EDGES:
        if missing <= edge:
            return f"<= {_hours(edge)} h"
    return f"> {_hours(GAP_EDGES[-1])} h"


def _hours(delta: timedelta) -> int:
    return int(delta / HOUR)


# --- Per-part statistics ----------------------------------------------------------


def _is_numeric(dtype: pl.DataType) -> bool:
    return dtype.is_numeric() and dtype != pl.Boolean


def _stat_exprs(schema: Mapping[str, pl.DataType]) -> list[pl.Expr]:
    exprs = []
    for name, dtype in schema.items():
        col = pl.col(name)
        exprs += [
            col.null_count().alias(f"{name}|nulls"),
            col.count().alias(f"{name}|non_null"),
        ]
        if _is_numeric(dtype):
            exprs += [
                col.min().alias(f"{name}|min"),
                col.max().alias(f"{name}|max"),
                col.cast(pl.Float64).sum().alias(f"{name}|sum"),
                (col == 0).sum().alias(f"{name}|zeros"),
                (col < 0).sum().alias(f"{name}|negatives"),
            ]
            if dtype.is_float():
                exprs.append(col.is_nan().sum().alias(f"{name}|nans"))
        elif dtype.is_temporal():
            exprs += [col.min().alias(f"{name}|min"), col.max().alias(f"{name}|max")]
    return exprs


def _update_columns(
    stats: dict[str, ColumnStats], lf: pl.LazyFrame, schema: Mapping[str, pl.DataType]
) -> None:
    row = lf.select(_stat_exprs(schema)).collect(engine="streaming").row(0, named=True)

    for name, dtype in schema.items():
        s = stats[name]
        s.nulls += row[f"{name}|nulls"]
        s.non_null += row[f"{name}|non_null"]
        if f"{name}|min" in row:
            s.merge_extremes(row[f"{name}|min"], row[f"{name}|max"])
        if _is_numeric(dtype):
            s.total += row[f"{name}|sum"] or 0.0
            s.zeros += row[f"{name}|zeros"]
            s.negatives += row[f"{name}|negatives"]
            s.nans += row.get(f"{name}|nans", 0)
        if not s.overflow:
            counts = lf.group_by(name).len().collect(engine="streaming")
            s.add_values(counts, name)


def _monthly(
    lf: pl.LazyFrame, time_column: str, entity: str | None, columns: Iterable[str]
) -> pl.DataFrame:
    aggs = [pl.len().alias("rows")]
    aggs += [pl.col(c).null_count().alias(c) for c in columns]
    if entity is not None:
        aggs.append(pl.col(entity).unique().alias("_entities"))
    return (
        lf.group_by(pl.col(time_column).dt.truncate("1mo").alias("month"))
        .agg(aggs)
        .collect(engine="streaming")
    )


def duplicate_report(
    lf: pl.LazyFrame, keys: list[str], time_column: str | None
) -> dict[str, object]:
    """Rows sharing a key, split into exact copies and conflicting rows.

    Returns counts plus, for conflicting keys, how many keys differ in each column:
    that column usually shows what the real key is.
    """
    dup_keys = lf.group_by(keys).len().filter(pl.col("len") > 1).drop("len")
    rows = lf.join(dup_keys, on=keys, how="semi").collect(engine="streaming")
    if rows.is_empty():
        return {"rows_beyond_first": 0}

    distinct = rows.unique()
    n_keys = rows.select(keys).n_unique()
    per_key = distinct.group_by(keys).agg(
        pl.len().alias("_versions"), pl.all().exclude(keys).n_unique()
    )
    conflicting = per_key.filter(pl.col("_versions") > 1)
    differing = {
        c: int((conflicting[c] > 1).sum())
        for c in conflicting.columns
        if c not in (*keys, "_versions")
    }
    report: dict[str, object] = {
        "rows_beyond_first": rows.height - n_keys,
        "exact_copy_rows": rows.height - distinct.height,
        "keys_duplicated": n_keys,
        "keys_with_conflicting_values": conflicting.height,
        "keys_differing_by_column": {c: n for c, n in differing.items() if n},
    }
    if time_column is not None:
        by_month = (
            rows.group_by(pl.col(time_column).dt.truncate("1mo").alias("month"))
            .len()
            .sort("month")
        )
        # Every row sharing a key, copies included (twice rows_beyond_first for pairs).
        report["rows_sharing_a_key_by_month"] = {
            str(m.date() if isinstance(m, datetime) else m): n
            for m, n in by_month.iter_rows()
        }
    return report


# --- Profile of one source --------------------------------------------------------


@dataclass
class SourceProfile:
    source: str
    fingerprint: str
    row_filter: str
    rows_in_bronze: int
    rows_profiled: int
    columns: dict[str, ColumnStats]
    monthly: pl.DataFrame | None
    grid: GridAccumulator | None
    entity: str | None
    duplicates: dict[str, object]


def profile_source(
    paths: DataPaths, spec: SourceSpec, config: ProfileConfig
) -> SourceProfile:
    """Profile one bronze source; see the module docstring for what is measured."""
    folder = paths.bronze / spec.name
    meta = json.loads((folder / BRONZE_META_FILE).read_text())
    parts = sorted(folder.glob("part-*.parquet"))
    schema = pl.scan_parquet(parts[0]).collect_schema()
    columns = {name: ColumnStats(str(dtype)) for name, dtype in schema.items()}
    # Timestamps are summarised by their range; counting their values costs a pass
    # per part and says nothing the monthly coverage doesn't.
    for name, dtype in schema.items():
        if dtype.is_temporal():
            columns[name].overflow = True

    def scan(files: list[Path]) -> pl.LazyFrame:
        lf = pl.scan_parquet(files)
        return lf.filter(config.row_filter) if config.row_filter is not None else lf

    # Time-ordered sources are processed part by part; static ones whole.
    chunks = [[p] for p in parts] if spec.time_column else [parts]
    grid = GridAccumulator(config.grid.step) if config.grid else None
    monthly_frames = []
    rows_profiled = 0

    for chunk in chunks:
        lf = scan(chunk)
        _update_columns(columns, lf, schema)
        rows_profiled += lf.select(pl.len()).collect(engine="streaming").item()

        if spec.time_column is not None:
            monthly_frames.append(
                _monthly(lf, spec.time_column, config.entity, schema.names())
            )
        if grid is not None and config.entity is not None:
            frame = (
                lf.select(pl.col(config.entity), config.grid.instant.alias("_t"))
                .drop_nulls()
                .unique()
                .sort(config.entity, "_t")
                .collect(engine="streaming")
            )
            grid.add_part(frame, config.entity)

    monthly = _merge_monthly(monthly_frames) if monthly_frames else None
    # Duplicates only exist where bronze counted them (with a row filter, a subset).
    dup_parts = [p for p in meta["parts"] if p.get("duplicate_key_rows", 0) > 0]
    if spec.time_column is None:
        duplicates = (
            duplicate_report(scan(parts), list(spec.unique_keys), None)
            if meta["duplicate_key_rows"]
            else {"rows_beyond_first": 0}
        )
    elif dup_parts:
        duplicates = duplicate_report(
            scan([folder / p["part"] for p in dup_parts]),
            list(spec.unique_keys),
            spec.time_column,
        )
    else:
        duplicates = {"rows_beyond_first": 0}

    logger.info(
        "%s: %d of %d rows profiled, %s duplicate rows",
        spec.name,
        rows_profiled,
        meta["rows"],
        duplicates["rows_beyond_first"],
    )
    return SourceProfile(
        source=spec.name,
        fingerprint=meta["fingerprint"],
        row_filter=config.row_filter_label or "none",
        rows_in_bronze=meta["rows"],
        rows_profiled=rows_profiled,
        columns=columns,
        monthly=monthly,
        grid=grid,
        entity=config.entity,
        duplicates=duplicates,
    )


def _merge_monthly(frames: list[pl.DataFrame]) -> pl.DataFrame:
    """Sum counts per month across parts; union entity sets (parts can split months)."""
    combined = pl.concat(frames)
    value_cols = [c for c in combined.columns if c not in ("month", "_entities")]
    aggs = [pl.col(c).sum() for c in value_cols]
    if "_entities" in combined.columns:
        aggs.append(
            pl.col("_entities")
            .list.explode(keep_nulls=False, empty_as_null=False)
            .n_unique()
            .alias("entities")
        )
    return combined.group_by("month").agg(aggs).sort("month")


# --- Reports ----------------------------------------------------------------------


def column_table(profile: SourceProfile) -> pl.DataFrame:
    rows = []
    for name, s in profile.columns.items():
        mean = s.total / s.non_null if s.non_null and s.total else None
        top = ", ".join(f"{v!s} ({n})" for v, n in s.values.most_common(TOP_VALUES))
        rows.append(
            {
                "column": name,
                "dtype": s.dtype,
                "nulls": s.nulls,
                "null_%": round(100 * s.nulls / profile.rows_profiled, 3)
                if profile.rows_profiled
                else None,
                "nans": s.nans,
                "distinct": s.distinct,
                "min": _text(s.minimum),
                "max": _text(s.maximum),
                "mean": _text(round(mean, 4) if mean is not None else None),
                "zeros": s.zeros,
                "negatives": s.negatives,
                "top_values": top if len(s.values) <= MAX_TRACKED_VALUES else "",
            }
        )
    return pl.DataFrame(rows)


def gap_table(grid: GridAccumulator) -> pl.DataFrame:
    labels = [gap_class(edge) for edge in GAP_EDGES] + [gap_class(GAP_EDGES[-1] * 2)]
    return pl.DataFrame(
        {
            "gap_length": labels,
            "gaps": [grid.gap_counts[label] for label in labels],
            "missing_steps": [grid.gap_missing[label] for label in labels],
        }
    )


def entity_table(grid: GridAccumulator, entity: str) -> pl.DataFrame:
    rows = [
        {
            entity: name,
            "first": span.first,
            "last": span.last,
            "present_steps": span.present,
            "missing_steps": span.missing // grid.step,
            "longest_gap_h": round(span.longest_gap / HOUR, 1),
        }
        for name, span in grid.spans.items()
    ]
    return pl.DataFrame(rows).sort("missing_steps", descending=True)


def _text(value: object) -> str:
    return "" if value is None else str(value)


def _markdown(frame: pl.DataFrame) -> str:
    with pl.Config(
        tbl_formatting="MARKDOWN",
        tbl_hide_column_data_types=True,
        tbl_hide_dataframe_shape=True,
        tbl_rows=-1,
        tbl_cols=-1,
        fmt_str_lengths=120,
        tbl_width_chars=10_000,
    ):
        return str(frame)


def summary_row(profile: SourceProfile) -> dict[str, object]:
    grid = profile.grid
    null_cells = sum(s.nulls for s in profile.columns.values())
    cells = profile.rows_profiled * len(profile.columns)
    return {
        "source": profile.source,
        "rows_in_bronze": profile.rows_in_bronze,
        "rows_profiled": profile.rows_profiled,
        "null_cells_%": round(100 * null_cells / cells, 2) if cells else None,
        "duplicate_rows": profile.duplicates["rows_beyond_first"],
        "entities": len(grid.spans) if grid else None,
        "entities_with_gaps": sum(1 for s in grid.spans.values() if s.missing)
        if grid
        else None,
        "missing_entity_steps": sum(grid.gap_missing.values()) if grid else None,
    }


def render_markdown(profile: SourceProfile) -> str:
    lines = [
        f"# Bronze profile: `{profile.source}`",
        "",
        f"- Bronze fingerprint: `{profile.fingerprint}`",
        f"- Row filter: {profile.row_filter}",
        f"- Rows: {profile.rows_profiled:,} profiled of {profile.rows_in_bronze:,}",
        "",
        "## Columns",
        "",
        _markdown(column_table(profile)),
        "",
        "## Duplicate keys",
        "",
        "```json",
        json.dumps(profile.duplicates, indent=2, default=str),
        "```",
    ]
    if profile.grid is not None and profile.entity is not None:
        entities = entity_table(profile.grid, profile.entity)
        lines += [
            "",
            f"## Gaps on the {profile.grid.step} grid, per `{profile.entity}`",
            "",
            "Gaps are counted between an entity's first and last row only.",
            "",
            _markdown(gap_table(profile.grid)),
            "",
            f"Entities with the most missing steps (of {entities.height}):",
            "",
            _markdown(entities.head(TOP_ENTITIES)),
        ]
    if profile.monthly is not None:
        monthly = profile.monthly.with_columns(pl.col("month").cast(pl.Date))
        with_nulls = [
            c
            for c in monthly.columns
            if c not in ("month", "rows", "entities") and monthly[c].sum() > 0
        ]
        keep = [
            "month",
            "rows",
            *(["entities"] if "entities" in monthly.columns else []),
        ]
        lines += [
            "",
            "## Monthly coverage",
            "",
            "Rows, distinct entities and null counts of the columns that have any.",
            "",
            _markdown(monthly.select(*keep, *with_nulls)),
        ]
    return "\n".join(lines) + "\n"


def write_profile(profile: SourceProfile, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{profile.source}.md").write_text(render_markdown(profile))

    payload = {
        "summary": summary_row(profile),
        "fingerprint": profile.fingerprint,
        "row_filter": profile.row_filter,
        "columns": column_table(profile).to_dicts(),
        "duplicates": profile.duplicates,
    }
    if profile.grid is not None and profile.entity is not None:
        payload["gaps"] = gap_table(profile.grid).to_dicts()
        payload["entities"] = entity_table(profile.grid, profile.entity).to_dicts()
    if profile.monthly is not None:
        payload["monthly"] = profile.monthly.to_dicts()
    (out_dir / f"{profile.source}.json").write_text(
        json.dumps(payload, indent=1, default=str)
    )


def write_index(out_dir: Path) -> None:
    """Summary table of every profile written so far."""
    rows = [
        json.loads(p.read_text())["summary"] for p in sorted(out_dir.glob("*.json"))
    ]
    text = "# Bronze profiles\n\n" + _markdown(pl.DataFrame(rows)) + "\n"
    (out_dir / "index.md").write_text(text)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Profile bronze sources.")
    parser.add_argument(
        "--source", action="append", choices=sorted(SOURCES), help="repeatable"
    )
    parser.add_argument(
        "--data-root", help=f"data root (default: ${DATA_ROOT_ENV_VAR}, else src/data)"
    )
    parser.add_argument("--save-log", action="store_true")
    args = parser.parse_args(argv)

    log_root = resolve_log_root()
    log_file = new_log_file(log_root, LOG_STEP) if args.save_log else None
    setup_logging(logging.INFO, log_file)

    paths = DataPaths.resolve(args.data_root)
    out_dir = paths.profiles / LAYER
    for name in args.source or sorted(SOURCES):
        profile = profile_source(
            paths, SOURCES[name], PROFILES.get(name, ProfileConfig())
        )
        write_profile(profile, out_dir)
    write_index(out_dir)
    logger.info("profiles written to %s", out_dir)


if __name__ == "__main__":
    main()
