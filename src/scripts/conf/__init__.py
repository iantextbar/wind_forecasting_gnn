"""Hydra configs of the model stage: YAML groups in this package, dataclass
schemas in :mod:`scripts.conf.schema` (D-041).

Compose through :func:`compose`, the same in a script, a notebook and a test: it
uses Hydra's Compose API (never ``@hydra.main``, which parses ``sys.argv`` and
changes the working directory, CLAUDE.md) and validates the result.
"""

from __future__ import annotations

import inspect
from collections.abc import Mapping, Sequence

from hydra import compose as hydra_compose
from hydra import initialize_config_module
from hydra.core.config_store import ConfigStore
from hydra.utils import get_object
from omegaconf import DictConfig, OmegaConf

from scripts.conf.schema import INJECTED, Config
from scripts.loader.ranges import MODES

CONFIG_MODULE = __name__
ROOT_CONFIG = "config"
SCHEMA_NAME = "schema"
HYDRA_VERSION_BASE = "1.3"
# Hydra keys of a _target_ node that are not parameters of the target.
_HYDRA_KEYS = frozenset({"_target_", "_recursive_", "_convert_", "_partial_", "_args_"})


class ConfigError(ValueError):
    """A composed config that cannot make a run."""


def register_schemas() -> None:
    """Put the root schema where ``config.yaml``'s defaults list finds it."""
    ConfigStore.instance().store(name=SCHEMA_NAME, node=Config)


def compose(overrides: Sequence[str] = ()) -> DictConfig:
    """The validated root config with ``overrides`` (``group=option``,
    ``key=value``), as on the command line."""
    register_schemas()
    with initialize_config_module(
        config_module=CONFIG_MODULE, version_base=HYDRA_VERSION_BASE
    ):
        cfg = hydra_compose(config_name=ROOT_CONFIG, overrides=list(overrides))

    validate(cfg)
    return cfg


def validate(cfg: DictConfig) -> None:
    """Raise :class:`ConfigError` unless every value is set and every object node
    matches its target: an importable ``_target_``, only keys that are parameters
    of it, and every required parameter given or injected by the run. ``edges``
    and ``decay`` are checked only for a model that :func:`takes` them."""
    if missing := sorted(OmegaConf.missing_keys(cfg)):
        raise ConfigError(f"config values not set: {missing}")
    # `+key=value` opens the config while composing; merging its plain values
    # into the schema again refuses any key the schema does not declare.
    try:
        OmegaConf.merge(OmegaConf.structured(Config), OmegaConf.to_container(cfg))
    except Exception as error:
        raise ConfigError(f"config does not match its schema: {error}") from error
    if cfg.run.mode not in MODES:
        raise ConfigError(f"run.mode {cfg.run.mode!r}; expected one of {MODES}")

    model = check_target(cfg.model, "model", INJECTED["model"])
    for group, injected in INJECTED.items():
        # The run builds the edge builder and the decay only to pass them to the
        # model. A fitted baseline takes neither, so their targets (torch modules)
        # are not imported, and its config composes where torch is absent.
        if group == "model" or (group in INJECTED["model"] and not takes(model, group)):
            continue
        check_target(cfg[group], group, injected)


def takes(parameters: Mapping[str, inspect.Parameter], name: str) -> bool:
    """Whether a target with ``parameters`` can be passed ``name``: the rule
    for whether the run builds the ``edges`` and ``decay`` groups for a model."""
    return name in parameters or any(
        p.kind is p.VAR_KEYWORD for p in parameters.values()
    )


def check_target(
    node: DictConfig, group: str, injected: frozenset[str]
) -> Mapping[str, inspect.Parameter]:
    """Check one ``_target_`` node against the signature of what it builds, and
    return that signature's parameters."""
    if not isinstance(node, DictConfig) or "_target_" not in node:
        raise ConfigError(f"{group}: needs a _target_ (the class or function to build)")
    try:
        target = get_object(node._target_)
    except Exception as error:
        raise ConfigError(
            f"{group}: cannot import {node._target_!r}: {error}"
        ) from error

    parameters = _parameters(target)
    keys = set(node.keys()) - _HYDRA_KEYS
    open_kwargs = any(p.kind is p.VAR_KEYWORD for p in parameters.values())
    if clash := sorted(keys & injected):
        raise ConfigError(f"{group}: {clash} are passed in by the run, not configured")
    if not open_kwargs and (unknown := sorted(keys - set(parameters))):
        raise ConfigError(
            f"{group}: unknown keys {unknown} for {node._target_}; it takes "
            f"{sorted(set(parameters) - injected)}"
        )
    required = {
        name
        for name, p in parameters.items()
        if p.default is p.empty and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
    }
    if absent := sorted(required - keys - injected):
        raise ConfigError(f"{group}: {node._target_} needs {absent}")

    return parameters


def _parameters(target: object) -> Mapping[str, inspect.Parameter]:
    """The parameters ``target`` is called with. A class that inherits its
    ``__init__`` from a library base (``nn.Module``'s ``*args, **kwargs``) takes
    none: reading that signature would accept any key."""
    if inspect.isclass(target):
        owner = next(c for c in target.__mro__ if "__init__" in vars(c))
        inherited = owner is not target and not owner.__module__.startswith("scripts.")
        if inherited:
            return {}

    return inspect.signature(target).parameters
