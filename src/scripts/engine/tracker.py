"""Where a run's metrics, tables and files go: W&B in real runs (``train/``), the
log in tests and offline work (MODEL_PLAN §C, D-013).

``Tracker`` is a protocol, so the engine and evaluation never import W&B; the run
injects one. Needs no torch.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

import polars as pl

logger = logging.getLogger(__name__)


class Tracker(Protocol):
    """One run's record. ``start`` first, ``finish`` last, the rest in between."""

    def start(
        self, key: str, config: Mapping[str, Any], record: Mapping[str, Any]
    ) -> None:
        """Open the run ``key`` (the run key is the tracker's run id, so a resumed
        run continues the same record), with its resolved config and run record
        (commit, gold hash, seed, host, GPU, versions, download dates)."""
        ...

    def log(self, metrics: Mapping[str, float], step: int) -> None:
        """Scalars at ``step`` (an epoch or a global step)."""
        ...

    def summary(self, values: Mapping[str, Any]) -> None:
        """Final values of the run (best epoch, scores)."""
        ...

    def table(self, name: str, frame: pl.DataFrame) -> None:
        """A table, e.g. a metric table from ``evaluation``."""
        ...

    def artifact(
        self,
        path: Path,
        name: str,
        kind: str,
        aliases: Sequence[str],
        metadata: Mapping[str, Any],
    ) -> None:
        """A versioned file or folder (``kind`` ``model`` or ``forecasts``), with
        aliases such as ``latest``, ``best`` or ``final``."""
        ...

    def finish(self, ok: bool) -> None:
        """Close the run; ``ok`` is False when it ended in an error."""
        ...


class LogTracker:
    """A tracker that writes to the log and keeps every call in :attr:`events`,
    for tests and runs without W&B."""

    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    def _record(self, event: str, **payload: Any) -> None:
        self.events.append((event, payload))

    def start(
        self, key: str, config: Mapping[str, Any], record: Mapping[str, Any]
    ) -> None:
        self._record("start", key=key, config=dict(config), record=dict(record))
        logger.info("run %s started: %s", key, dict(record))

    def log(self, metrics: Mapping[str, float], step: int) -> None:
        self._record("log", metrics=dict(metrics), step=step)
        shown = ", ".join(f"{k}={v:.6g}" for k, v in metrics.items())
        logger.info("step %d: %s", step, shown)

    def summary(self, values: Mapping[str, Any]) -> None:
        self._record("summary", values=dict(values))
        logger.info("summary: %s", dict(values))

    def table(self, name: str, frame: pl.DataFrame) -> None:
        self._record("table", name=name, frame=frame)
        logger.info("table %s: %d rows × %d columns", name, frame.height, frame.width)

    def artifact(
        self,
        path: Path,
        name: str,
        kind: str,
        aliases: Sequence[str],
        metadata: Mapping[str, Any],
    ) -> None:
        self._record(
            "artifact",
            path=Path(path),
            name=name,
            kind=kind,
            aliases=list(aliases),
            metadata=dict(metadata),
        )
        logger.info("artifact %s (%s) %s: %s", name, kind, list(aliases), path)

    def finish(self, ok: bool) -> None:
        self._record("finish", ok=ok)
        logger.info("run finished %s", "ok" if ok else "with an error")
