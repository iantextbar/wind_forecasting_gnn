"""Measure the edge builders on real gold (MODEL_PLAN §E M3, §A.1).

``uv run python -m scripts.edges.builders.measure [--save-log]`` logs:

- the hard-mask densities §A.1 quotes: ``hourly_hard`` at T' = 1 on one train
  hour per day (median, 10th and 90th percentile share of ordered pairs on, mean
  in-degree), and the ``prevailing`` graph's share;
- ``matched_k``, the ``distance_topk`` k matched to the hourly graph's mean
  in-degree (D-025), and DCRNN's kernel width (std of the pair distances) for
  ``distance_kernel``;
- per builder, at B = 32 train origins and T' = 1 and L: edges, edges per graph,
  and the edge list's memory (index + features). Samples are built one at a time
  and summed, so ``full`` per hour (about 124M edges, over 2 GB) is counted
  without being held; edges per sample do not depend on the rest of the batch.

Reads gold only (through ``GoldView``) and the builders' committed YAMLs.
"""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass
from importlib.resources import files

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from torch import Tensor

from scripts.edges.base import FARM, EdgeBuilder, Edges
from scripts.edges.builders.distance import matched_k
from scripts.gold.store import GoldStore
from scripts.loader.batch import Batch, StaticContext
from scripts.loader.stats import WIND, StatsConfig, fit_stats
from scripts.loader.view import GoldView
from scripts.utils.cli import build_parser, start_run

logger = logging.getLogger(__name__)

LOG_STEP = "model/edges"
CONF = files("scripts.conf")
BUILDERS = ("none", "full", "distance_topk", "prevailing", "hourly_hard")
FIT_SPLIT = "train"
HOURS_PER_DAY = 24
PERCENTILES = (10, 50, 90)
INDEX_BYTES = 2 * 8  # one long source and one long destination per edge
MIB = 2**20


@dataclass(frozen=True)
class Size:
    """Edges of one builder over a batch: count, graphs, memory (bytes)."""

    edges: int
    graphs: int
    index_bytes: int
    feature_bytes: int
    features: int
    seconds: float


def density(edges: Edges) -> Tensor:
    """``[B·T']`` share of ordered pairs i ≠ j that are on, per graph."""
    n = edges.nodes
    graph = edges.index[0] // n
    links = torch.bincount(graph[~edges.self_loop], minlength=edges.graphs)

    return links.double() / (n * (n - 1))


def mean_in_degree(edges: Edges) -> float:
    """Mean incoming edges per node and graph, self-loops excluded."""
    links = int((~edges.self_loop).sum())

    return links / (edges.graphs * edges.nodes)


def wind_batch(view: GoldView, origins: np.ndarray, lookback: int) -> Batch:
    """A batch holding only the ERA5 wind of ``lookback`` hours up to each origin
    (``[O]`` gold time indices, each ≥ ``lookback`` − 1), for measuring builders
    without the loader. Other fields are empty or zero."""
    hours = origins[:, None] + np.arange(1 - lookback, 1)[None, :]
    u, v = (view.array(key)[hours] for key in WIND)
    wind = torch.as_tensor(np.stack([u, v], axis=-1), dtype=torch.float32)
    b, n = len(origins), len(view.node_ids)

    return Batch(
        origin=torch.as_tensor(origins, dtype=torch.long),
        x=torch.zeros(b, lookback, n, 0),
        exists=torch.ones(b, lookback, n, dtype=torch.bool),
        wind=wind,
        calendar=torch.zeros(b, lookback, 0),
        y=torch.zeros(b, 0, n),
        y_mask=torch.zeros(b, 0, n, dtype=torch.bool),
    )


def builder_from_yaml(name: str, context: StaticContext, **overrides) -> EdgeBuilder:
    """The builder ``conf/edges/<name>.yaml`` configures, with ``overrides``."""
    node = _conf("edges", name)

    # Built as a partial, then called: instantiate() would turn the injected
    # StaticContext dataclass into a DictConfig.
    return instantiate(OmegaConf.merge(node, overrides), _partial_=True)(context)


def size(
    builder: EdgeBuilder, view: GoldView, origins: np.ndarray, lookback: int
) -> Size:
    """Edges of ``builder`` over the batch of ``origins``, built one sample at a
    time."""
    edges = graphs = index_bytes = feature_bytes = features = 0
    seconds = 0.0
    for origin in origins:
        batch = wind_batch(view, np.array([origin]), lookback)
        start = time.perf_counter()
        with torch.no_grad():
            built = builder(batch)[FARM]
        seconds += time.perf_counter() - start
        edges += built.index.shape[1]
        graphs += built.graphs
        index_bytes += built.index.shape[1] * INDEX_BYTES
        feature_bytes += built.features.numel() * built.features.element_size()
        features = built.features.shape[1]

    return Size(edges, graphs, index_bytes, feature_bytes, features, seconds)


def measure(view: GoldView, batch_size: int, lookback: int) -> None:
    """Log the densities, matched k, kernel width and per-builder sizes at
    ``batch_size`` origins with ``lookback`` input hours."""
    fit = view.split(FIT_SPLIT)
    stats_node = _conf("data", "gold").stats
    stats = fit_stats(view, fit, StatsConfig(**OmegaConf.to_container(stats_node)))
    context = StaticContext.build(view, stats)
    n = context.nodes

    # §A.1's density: one train hour per day, the hourly graph at each.
    daily = np.arange(fit.start, fit.stop, HOURS_PER_DAY)
    hourly = builder_from_yaml("hourly_hard", context)
    with torch.no_grad():
        edges = hourly(wind_batch(view, daily, lookback=1))[FARM]
    shares = density(edges).numpy()
    low, median, high = np.percentile(shares, PERCENTILES)
    in_degree = mean_in_degree(edges)
    logger.info(
        "hourly_hard on %d %s hours (one per day), N = %d: median %.1f%% of ordered "
        "pairs on (p10 %.1f%%, p90 %.1f%%), mean %.1f%%, mean in-degree %.1f",
        len(daily),
        FIT_SPLIT,
        n,
        100 * median,
        100 * low,
        100 * high,
        100 * shares.mean(),
        in_degree,
    )
    with torch.no_grad():
        prevailing = builder_from_yaml("prevailing", context)(
            wind_batch(view, daily[:1], 1)
        )[FARM]
    # §A.1's 10.9% was measured over the groups with a SIGEL direction only;
    # the run's graph also links the ERA5 stand-ins (D-004).
    on = prevailing.to_dense()[0, 0]
    sigel = torch.as_tensor(~stats.prevailing_fitted)
    off = ~torch.eye(n, dtype=torch.bool)
    logger.info(
        "prevailing: %.1f%% of ordered pairs on, mean in-degree %.1f; %.1f%% among "
        "the %d groups with a SIGEL direction (the other %d use the ERA5 stand-in)",
        100 * float(density(prevailing)[0]),
        mean_in_degree(prevailing),
        100 * float(on[sigel[:, None] & sigel[None, :] & off].double().mean()),
        int(sigel.sum()),
        n - int(sigel.sum()),
    )

    k = matched_k(in_degree, n)
    logger.info("matched_k: k = %d for a mean in-degree of %.2f", k, in_degree)
    # DCRNN's kernel width is the std of the distances. Over every pair it is
    # set by the ~2,000 km northeast–South gap; over the matched k-nearest pairs
    # it describes the edges the step-2 kernel actually weighs.
    distance = context.distance_km.double()
    topk = builder_from_yaml("distance_topk", context, k=k).one_graph
    near = topk[:, topk[0] != topk[1]]
    logger.info(
        "kernel width (std of distances, DCRNN's rule): %.1f km over all %d pairs, "
        "%.1f km over the %d pairs of the k = %d graph (median %.1f km)",
        float(distance[off].std()),
        n * (n - 1),
        float(distance[near[1], near[0]].std()),
        near.shape[1],
        k,
        float(distance[near[1], near[0]].median()),
    )

    # Sizes at B = batch_size: origins spread over train, each with a full window.
    origins = np.linspace(fit.start + lookback - 1, fit.stop - 1, batch_size).astype(
        int
    )
    # The committed YAMLs, except the k matched here.
    matched = {"distance_topk": {"k": k}}
    for name in BUILDERS:
        for per_hour, steps in ((False, 1), (True, lookback)):
            options = {"per_hour": per_hour} | matched.get(name, {})
            builder = builder_from_yaml(name, context, **options)
            found = size(builder, view, origins, lookback)
            logger.info(
                "%-13s B = %d, T' = %3d, N = %d: %11d edges (%7.1f per graph, "
                "%.2f%% of pairs incl. self-loops), index %8.1f MiB + features "
                "%8.1f MiB (%d), built in %.2f s",
                name,
                batch_size,
                steps,
                n,
                found.edges,
                found.edges / found.graphs,
                100 * found.edges / (found.graphs * n * n),
                found.index_bytes / MIB,
                found.feature_bytes / MIB,
                found.features,
                found.seconds,
            )


def _conf(group: str, name: str) -> DictConfig:
    """``conf/<group>/<name>.yaml`` of the package, as written."""
    return OmegaConf.load(str(CONF / group / f"{name}.yaml"))


def main(argv: list[str] | None = None) -> None:
    parser: argparse.ArgumentParser = build_parser(
        "Measure edge builders on real gold.", LOG_STEP, force_flag=False
    )
    # Defaults: the training batch and the input window runs use.
    parser.add_argument(
        "--batch-size", type=int, default=_conf("trainer", "default").batch_size
    )
    parser.add_argument("--lookback", type=int, default=_conf("data", "gold").lookback)
    args = parser.parse_args(argv)

    paths, _ = start_run(args)
    store = GoldStore.open(paths.gold)
    store.verify()
    logger.info("gold %s verified", store.content_hash[:12])
    measure(GoldView(store), args.batch_size, args.lookback)


if __name__ == "__main__":
    main()
