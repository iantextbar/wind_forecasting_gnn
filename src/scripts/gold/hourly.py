"""One silver long table → one dense ``[T, N]`` gold array (D-040).

Silver is read one UTC month at a time, which matches its parts, so memory holds the
output array and a month of rows. Each month is a plain reshape: the rows are
already sorted by group and hour. The keys are checked, never assumed: a row out of
place would otherwise put one group's value in another's column.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from scripts.gold.channels import ChannelSpec
from scripts.gold.static import GROUP
from scripts.silver.build import Reader
from scripts.silver.time import TIME, TIME_DTYPE


class GoldBuildError(RuntimeError):
    """Silver or a built array breaks what gold relies on."""


def hourly_array(
    spec: ChannelSpec, reader: Reader, time: np.ndarray, nodes: pl.DataFrame
) -> np.ndarray:
    """The channel ``spec`` as ``[T, N]``: float32, or what ``spec.finish`` returns.

    Args:
        time: ``[T]`` datetime64[s], UTC, the hourly labels of the rows.
        nodes: ``N`` rows; ``stable_group`` in column order.

    Silver nulls become NaN, or ``spec.null_value``. Raises unless every month
    holds exactly the rows (group, hour), sorted by group then hour.
    """
    if spec.axes != ("time", "node"):
        raise GoldBuildError(f"{spec.key}: cannot build axes {spec.axes} from groups")

    out = np.empty((len(time), nodes.height), dtype=np.float32)
    for start, stop in _month_ranges(time):
        hours = _utc_labels(time[start:stop])
        rows = (
            reader.silver(spec.table, (GROUP, TIME, spec.column))
            .filter(pl.col(TIME).is_between(hours[0], hours[-1]))
            .collect(engine="in-memory")  # keeps the order the parts are stored in
        )
        expected = nodes.select(GROUP).join(
            hours.to_frame(), how="cross", maintain_order="left_right"
        )
        if not rows.select(GROUP, TIME).equals(expected):
            raise GoldBuildError(
                f"{spec.table}, {hours[0]:%Y-%m}: rows are not exactly one per "
                f"(group, hour) sorted by both: found {rows.height}, expected "
                f"{expected.height}"
            )

        values = rows[spec.column].cast(pl.Float32)
        if spec.null_value is not None:
            values = values.fill_null(spec.null_value)
        out[start:stop] = values.to_numpy().reshape(nodes.height, stop - start).T

    return out if spec.finish is None else spec.finish(out)


def _month_ranges(time: np.ndarray) -> list[tuple[int, int]]:
    """``[start, stop)`` index ranges of the UTC months of ``time``."""
    months = time.astype("datetime64[M]")
    cuts = [0, *(np.flatnonzero(months[1:] != months[:-1]) + 1), len(time)]

    return [(int(a), int(b)) for a, b in zip(cuts, cuts[1:], strict=False)]


def _utc_labels(time: np.ndarray) -> pl.Series:
    """Naive datetime64 UTC labels as silver's time type."""
    return pl.Series(TIME, time.astype("datetime64[us]")).cast(TIME_DTYPE)
