"""A node subset of gold, the only way model code reads gold (D-040, D-041)."""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
import polars as pl

from scripts.gold.static import GROUP
from scripts.gold.store import TIME_AXIS, GoldStore

logger = logging.getLogger(__name__)

NODE_AXIS = "node"


class GoldView:
    """``GoldStore`` restricted to some nodes; the time axis stays gold's.

    Time indices are gold's own everywhere (origins, ranges, forecasts), so a view
    never renumbers hours and a run on a subset can be compared with one on all
    nodes. Selected nodes keep gold's order (sorted by ``stable_group``), whatever
    order they are given in, so column k means the same node in every array.

    Arrays come back read-only: a model that writes into its input would change
    what the next sample sees.
    """

    def __init__(self, store: GoldStore, nodes: Sequence[str] | None = None) -> None:
        all_ids = store.nodes[GROUP].to_list()
        if nodes is None:
            selected = np.arange(len(all_ids))
        else:
            selected = _positions(all_ids, nodes)

        self.store = store
        self.columns = selected
        self.node_ids: tuple[str, ...] = tuple(all_ids[i] for i in selected)
        logger.info(
            "gold view: %d of %d nodes, %d hours, content %s",
            len(self.node_ids),
            len(all_ids),
            len(store.time),
            store.content_hash[:12],
        )

    @property
    def content_hash(self) -> str:
        return self.store.content_hash

    @property
    def time(self) -> np.ndarray:
        """``[T]`` datetime64[s], UTC, the end of each hour (gold's whole axis)."""
        return self.store.time

    @property
    def nodes(self) -> pl.DataFrame:
        """The node table, ``N_sel`` rows in view order."""
        return self.store.nodes[self.columns.tolist()]

    def split(self, name: str) -> slice:
        """Gold time-index range of a D-020 split."""
        return self.store.split(name)

    @property
    def split_names(self) -> tuple[str, ...]:
        """Split names in time order."""
        return tuple(self.store.metadata["splits"])

    def info(self, key: str) -> dict:
        return self.store.info(key)

    def array(self, key: str) -> np.ndarray:
        """Gold array ``key`` with every node axis restricted to the view.

        ``[T, N_sel]`` for hourly arrays, ``[N_sel, N_sel]`` for pairwise ones
        (``[dst, src]``). Values are gold's: NaN where there is none.
        """
        axes = self.store.info(key)["axes"]
        if any(a not in (TIME_AXIS, NODE_AXIS) for a in axes):
            raise ValueError(f"{key}: axes {axes}; a view selects only node axes")

        selected = self.store.array(key)
        for dim, axis in enumerate(axes):
            if axis == NODE_AXIS:
                selected = np.take(selected, self.columns, axis=dim)
        selected.flags.writeable = False

        return selected


def _positions(all_ids: list[str], nodes: Sequence[str]) -> np.ndarray:
    """Gold columns of ``nodes``, sorted; unknown or repeated ids are refused."""
    if isinstance(nodes, str):
        raise TypeError("nodes must be a sequence of ids, not one string")
    if repeated := sorted({n for n in nodes if list(nodes).count(n) > 1}):
        raise ValueError(f"nodes listed twice: {repeated}")
    position = {node: i for i, node in enumerate(all_ids)}
    if unknown := sorted(set(nodes) - set(position)):
        raise ValueError(f"nodes not in gold: {unknown}")
    if not nodes:
        raise ValueError("a view needs at least one node")

    return np.sort([position[n] for n in nodes])
