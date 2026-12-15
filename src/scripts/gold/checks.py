"""Checks on a staged gold folder; all must pass before it replaces the old one.

The values are compared with silver along a path of their own: each silver row is
placed by its (group, hour) key, not by the reshape that built the arrays.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
import polars as pl

from scripts.gold.channels import ChannelSpec
from scripts.gold.hourly import GoldBuildError
from scripts.gold.static import GROUP
from scripts.gold.store import GoldStore
from scripts.silver.build import Reader
from scripts.silver.config import SilverConfig
from scripts.silver.splits import split_of
from scripts.silver.time import HOUR, TIME, study_window

logger = logging.getLogger(__name__)

# Persistence RMSE through gold must equal silver's: a shifted time axis or a
# swapped column would move it. Capacity factors, horizons in hours (D-022).
PERSISTENCE_HORIZONS = tuple(range(1, 13))
PERSISTENCE_TOLERANCE = 1e-5
PERSISTENCE_SPLIT = "train"
COVERAGE_KEYS = ("targets/measured", "targets/training", "inputs/capacity_factor")


def run_checks(
    store: GoldStore,
    reader: Reader,
    config: SilverConfig,
    channels: Sequence[ChannelSpec],
) -> None:
    """Raise :class:`GoldBuildError` unless ``store`` is sound and faithful."""
    store.verify()
    check_faithful(store, reader, config, channels)
    check_invariants(store)
    check_persistence(store, reader)
    log_coverage(store)


def check_faithful(
    store: GoldStore,
    reader: Reader,
    config: SilverConfig,
    channels: Sequence[ChannelSpec],
) -> None:
    """Every hourly value equals silver's as float32, on every (group, hour)."""
    groups = store.nodes[GROUP]
    shape = (len(store.time), len(groups))
    first_hour = study_window(config).start
    position = pl.DataFrame({GROUP: groups}).with_row_index("n")

    for spec in channels:
        rows = (
            reader.silver(spec.table, (GROUP, TIME, spec.column))
            .join(position.lazy(), on=GROUP, how="left")
            .select(
                ((pl.col(TIME) - first_hour).dt.total_seconds() // HOUR.seconds).alias(
                    "t"
                ),
                "n",
                pl.col(spec.column).cast(pl.Float32).alias("value"),
            )
            .collect()
        )
        flat = _flat_index(rows, shape, spec)

        values = rows["value"]
        missing = values.null_count()
        if spec.null_value is not None:
            values = values.fill_null(spec.null_value)
        expected = np.empty(shape[0] * shape[1], dtype=np.float32)
        expected[flat] = values.to_numpy()
        expected = expected.reshape(shape)
        if spec.finish is not None:
            expected = spec.finish(expected)

        found = store.array(spec.key)
        equal = (found == expected) | (np.isnan(found) & np.isnan(expected))
        if found.dtype != expected.dtype or not equal.all():
            raise GoldBuildError(
                f"{spec.key}: {int((~equal).sum())} values differ from silver "
                f"({found.dtype} against {expected.dtype})"
            )
        kept_nulls = spec.null_value is None and spec.finish is None
        if kept_nulls and store.info(spec.key)["missing"] != missing:
            raise GoldBuildError(
                f"{spec.key}: {store.info(spec.key)['missing']} missing, silver has "
                f"{missing} nulls"
            )
        logger.info(
            "check faithful %s: %d group-hours equal, %d silver nulls",
            spec.key,
            found.size,
            missing,
        )


def _flat_index(
    rows: pl.DataFrame, shape: tuple[int, int], spec: ChannelSpec
) -> np.ndarray:
    """Row → position in the flattened array; every position exactly once."""
    hours, nodes = shape
    if rows["n"].null_count() or rows.height != hours * nodes:
        raise GoldBuildError(
            f"{spec.table}: {rows.height} rows, {rows['n'].null_count()} of unknown "
            f"groups; expected {hours} hours × {nodes} groups"
        )
    t = rows["t"].to_numpy()
    if t.min() < 0 or t.max() >= hours:
        raise GoldBuildError(f"{spec.table}: rows outside the time axis")

    flat = t * nodes + rows["n"].to_numpy()
    if (np.bincount(flat, minlength=hours * nodes) != 1).any():
        raise GoldBuildError(f"{spec.table}: a (group, hour) is repeated or absent")

    return flat


def check_invariants(store: GoldStore) -> None:
    """What the loader relies on across arrays (D-040)."""
    capacity_factor = store.array("inputs/capacity_factor")
    capacity = store.array("inputs/capacity_mw")
    share = store.array("inputs/share_present")
    exists = store.array("inputs/exists")
    with_value = np.isfinite(capacity_factor)
    for name in store.names("targets"):
        with_value = with_value | np.isfinite(store.array(f"targets/{name}"))
    distance = store.array("static/distance_km")
    bearing = store.array("static/bearing_deg")

    failures = {
        "share_present is 0 exactly where capacity_factor is NaN": (share == 0)
        != np.isnan(capacity_factor),
        "capacity_mw is positive wherever an input or target exists": with_value
        & ~(capacity > 0),
        "a group with a value or a capacity exists": (
            with_value | np.isfinite(capacity)
        )
        & ~exists,
        "distance is symmetric": distance != distance.T,
        "distance has a zero diagonal": np.diag(distance) != 0,
        "bearing is NaN on the diagonal only": np.isnan(bearing)
        != np.eye(len(bearing), dtype=bool),
    }
    if found := {rule: int(bad.sum()) for rule, bad in failures.items() if bad.any()}:
        raise GoldBuildError(f"invariants broken (rule: cases): {found}")

    logger.info(
        "check invariants: %d rules hold; %d group-hours exist",
        len(failures),
        int(exists.sum()),
    )


def gold_persistence(
    store: GoldStore, split: str, horizons: Sequence[int]
) -> list[tuple[int, int, float]]:
    """``(h, scored pairs, RMSE)`` of forecasting ``targets/measured`` at t + h by
    ``inputs/capacity_factor`` at t, both inside ``split``. Capacity factor units.
    """
    part = store.split(split)
    origin = store.array("inputs/capacity_factor")[part].astype(np.float64)
    target = store.array("targets/measured")[part].astype(np.float64)

    results = []
    for h in horizons:
        error = target[h:] - origin[:-h]
        error = error[np.isfinite(error)]
        rmse = float(np.sqrt(np.mean(error**2))) if error.size else float("nan")
        results.append((h, error.size, rmse))

    return results


def silver_persistence(
    reader: Reader, split: str, horizons: Sequence[int]
) -> list[tuple[int, int, float]]:
    """The same scores from ``node_hour`` alone, whose grid has every hour."""
    columns = (GROUP, TIME, "input_capacity_factor", "target_capacity_factor")
    frame = (
        reader.silver("node_hour", columns)
        .filter(split_of() == split)
        .collect()
        .sort(GROUP, TIME)
    )

    results = []
    for h in horizons:
        error = frame.select(
            pl.col("target_capacity_factor")
            - pl.col("input_capacity_factor").shift(h).over(GROUP)
        ).to_series()
        mean_square = (error**2).mean()
        rmse = float("nan") if mean_square is None else mean_square**0.5
        results.append((h, error.len() - error.null_count(), rmse))

    return results


def check_persistence(store: GoldStore, reader: Reader) -> None:
    """Persistence through :class:`GoldStore` equals the direct silver query."""
    found = gold_persistence(store, PERSISTENCE_SPLIT, PERSISTENCE_HORIZONS)
    expected = silver_persistence(reader, PERSISTENCE_SPLIT, PERSISTENCE_HORIZONS)

    for (h, n, rmse), (_, silver_n, silver_rmse) in zip(found, expected, strict=True):
        logger.info(
            "check persistence %s h=%2d: RMSE %.6f gold, %.6f silver, %d pairs",
            PERSISTENCE_SPLIT,
            h,
            rmse,
            silver_rmse,
            n,
        )
        close = np.isclose(
            rmse, silver_rmse, rtol=0, atol=PERSISTENCE_TOLERANCE, equal_nan=True
        )
        if n != silver_n or not close:
            raise GoldBuildError(
                f"persistence h={h}: gold {rmse} over {n} pairs, silver "
                f"{silver_rmse} over {silver_n}"
            )


def log_coverage(store: GoldStore) -> None:
    """Per split: its length, and the share of existing group-hours with a value."""
    exists = store.array("inputs/exists")
    for split in store.metadata["splits"]:
        part = store.split(split)
        active = exists[part]
        shares = {
            key: (
                f"{100 * np.isfinite(store.array(key)[part][active]).mean():.1f}%"
                if active.any()
                else "-"
            )
            for key in COVERAGE_KEYS
        }
        logger.info(
            "coverage %s: %d hours, %d existing group-hours, %s",
            split,
            part.stop - part.start,
            int(active.sum()),
            shares,
        )
