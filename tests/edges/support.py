"""What the edge tests share: contexts, batches, YAML builders, edge keys.

Imported as ``edges.support`` (``tests`` is on the pytest path), so the decay
contract and every test file build graphs the same way.
"""

from __future__ import annotations

from importlib.resources import files

import numpy as np
import polars as pl
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch import Tensor

from scripts.edges.base import EdgeBuilder, EdgeDecay, Edges
from scripts.gold.static import geometry
from scripts.loader.batch import Batch, StaticContext

CONF = files("scripts.conf")
BUILDERS = ("none", "full", "distance_topk", "prevailing", "hourly_hard")
DECAYS = ("none", "distance_kernel", "learned_distance")
FIXED = ("none", "full", "distance_topk", "prevailing")
"""Builders whose edges do not follow the hourly wind."""


def yaml_node(group: str, name: str):
    return OmegaConf.load(str(CONF / group / f"{name}.yaml"))


def builder(name: str, context: StaticContext, **options) -> EdgeBuilder:
    """The builder ``conf/edges/<name>.yaml`` configures, with ``options``; a
    partial, so the context reaches it as itself, not as a DictConfig."""
    node = OmegaConf.merge(yaml_node("edges", name), options)
    return instantiate(node, _partial_=True)(context)


def decay(name: str, **options) -> EdgeDecay:
    """The decay ``conf/edges/decay/<name>.yaml`` configures, with ``options``."""
    node = OmegaConf.merge(yaml_node("edges/decay", name), options)
    return instantiate(node)


def line_context(
    longitudes: list[float], latitude: float = -5.0, prevailing_from_deg: float = 90.0
) -> StaticContext:
    """Nodes on one parallel, west to east in the order given; every node's
    prevailing wind from ``prevailing_from_deg``."""
    n = len(longitudes)
    nodes = pl.DataFrame({"latitude": [latitude] * n, "longitude": longitudes})
    pairs = geometry(nodes)
    bearing = torch.as_tensor(np.radians(pairs["bearing_deg"].astype(np.float64)))

    return StaticContext(
        node_ids=tuple(f"N{i}" for i in range(n)),
        region_names=("Nordeste",),
        region=torch.zeros(n, dtype=torch.long),
        distance_km=torch.as_tensor(pairs["distance_km"], dtype=torch.float32),
        sin_bearing=torch.sin(bearing).float(),
        cos_bearing=torch.cos(bearing).float(),
        prevailing_from_deg=torch.full((n,), prevailing_from_deg),
        fit_hours=torch.full((n,), 1000, dtype=torch.long),
    )


def batch(wind: Tensor, horizon: int = 3) -> Batch:
    """A batch around ``wind`` ``[B, L, N, 2]`` (m/s); other fields are zeros."""
    b, lookback, n, _ = wind.shape
    return Batch(
        origin=torch.arange(b),
        x=torch.zeros(b, lookback, n, 2),
        exists=torch.ones(b, lookback, n, dtype=torch.bool),
        wind=wind,
        calendar=torch.zeros(b, lookback, 4),
        y=torch.randn(b, horizon, n),
        y_mask=torch.ones(b, horizon, n, dtype=torch.bool),
    )


def blowing_from(from_deg: float, speed: float, shape: tuple[int, ...]) -> Tensor:
    """``[*shape, 2]`` u, v (m/s) of a wind from ``from_deg`` everywhere."""
    radians = np.radians(from_deg)
    u, v = -speed * np.sin(radians), -speed * np.cos(radians)
    return torch.tensor([u, v], dtype=torch.float32).expand(*shape, 2).clone()


def mixed_wind(samples: int, lookback: int, nodes: int, seed: int = 0) -> Tensor:
    """``[B, L, N, 2]`` random winds (m/s), with one calm and one missing source
    per hour, so every builder and decay meets both."""
    generator = torch.Generator().manual_seed(seed)
    wind = 8 * torch.randn(samples, lookback, nodes, 2, generator=generator)
    wind[:, :, 0] = 0.0
    wind[:, :, 1] = torch.nan
    return wind


def keyed(edges: Edges) -> dict[tuple[int, int], int]:
    """(source, destination) flat index → column of the edge in ``edges``."""
    return {(s, d): k for k, (s, d) in enumerate(edges.index.T.tolist())}


def graph_of(edges: Edges) -> Tensor:
    """``[E]`` the graph g = b·T' + t of each edge."""
    return edges.index[1] // edges.nodes
