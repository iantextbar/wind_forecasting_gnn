"""Dataclass schemas of the config groups: Hydra validates every composed config
against them, so an unknown key or a wrong type fails at compose time (D-041).

Groups that build an object (``model``, ``edges``, ``decay``, ``tracking``) are
``_target_`` nodes: their keys are the target's parameters, checked against its
signature by :func:`scripts.conf.validate`, so adding a model is a module and a
YAML, with nothing to register here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from omegaconf import MISSING

from scripts.loader.stats import StatsConfig


@dataclass
class NodesConfig:
    """The node subset (``data/nodes``), e.g. the dev list (D-012).

    Attributes:
        ids: ``stable_group`` ids; None for every node of gold.
        rule: how the list was chosen, kept with it.
    """

    ids: list[str] | None = None
    rule: str = MISSING


@dataclass
class DataConfig:
    """Loader settings (``data``; meanings in ``conf/data/gold.yaml``)."""

    gold_root: str | None = MISSING
    nodes: NodesConfig = field(default_factory=NodesConfig)
    lookback: int = MISSING
    horizon: int = MISSING
    inputs: list[str] = MISSING
    target_scale: str = MISSING
    capacity_history_half_lives_hours: list[int] = MISSING
    capacity_history_dip_hours: int = MISSING
    era5_lag_hours: int = MISSING
    weather_features: bool = MISSING
    local_hour_feature: bool = MISSING
    stats: StatsConfig = MISSING


@dataclass
class TrainerConfig:
    """Training-loop settings (``trainer``; meanings in its YAML).

    ``loss`` and ``scheduler`` are ``_target_`` nodes the engine instantiates: the
    masked loss (``scripts.engine.losses``), and an epoch-stepped learning-rate
    scheduler, or None for a constant rate. The engine builds the scheduler on its
    optimizer itself, so the node takes no ``_partial_`` key.
    """

    max_epochs: int = MISSING
    patience: int = MISSING
    fixed_epochs: int | None = MISSING
    batch_size: int = MISSING
    lr: float = MISSING
    weight_decay: float = MISSING
    grad_clip_norm: float | None = MISSING
    precision: str = MISSING
    require_bf16: bool = MISSING
    checkpoint_minutes: float = MISSING
    loss: Any = MISSING
    scheduler: Any = None


@dataclass
class RunConfig:
    """What kind of run (``run``): ranges (``loader.ranges.run_ranges``) and seed."""

    mode: str = MISSING
    allow_test: bool = MISSING
    fit_last_hours: int | None = MISSING
    seed: int = MISSING
    deterministic: bool = MISSING


@dataclass
class EvalConfig:
    """Scoring settings (``eval``; meanings in its YAML)."""

    score_target: str = MISSING
    second_target: str = MISSING
    band: list[int] = MISSING
    short_history_hours: int = MISSING


@dataclass
class Config:
    """The root config. ``decay`` is the ``edges/decay`` group, kept at the root
    so the builder and the decay are each one ``_target_`` node (§A.2)."""

    name: str = MISSING
    data: DataConfig = MISSING
    model: Any = MISSING
    edges: Any = MISSING
    decay: Any = MISSING
    trainer: TrainerConfig = MISSING
    run: RunConfig = MISSING
    tracking: Any = MISSING
    eval: EvalConfig = MISSING


# Parameters the run passes in when it builds each object; a YAML may not set them.
INJECTED: dict[str, frozenset[str]] = {
    "model": frozenset({"dims", "context", "edges", "decay"}),
    "edges": frozenset({"context"}),
    "decay": frozenset(),
    "tracking": frozenset(),
}
