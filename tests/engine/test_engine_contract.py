"""The engine serves every model alike, logs instead of printing, and implements
the contract of ``engine.base`` (MODEL_PLAN §C, §E)."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

from omegaconf import OmegaConf

import scripts.engine
from scripts.conf.schema import TrainerConfig
from scripts.engine.base import Predict, Train
from scripts.engine.loop import predict, train
from scripts.engine.tracker import LogTracker

ENGINE = Path(scripts.engine.__file__).parent
# What the engine may import from the rest of the package: the batch contract
# and the model base class, nothing of a particular model.
ALLOWED = ("scripts.engine", "scripts.loader.batch", "scripts.models.base")


def modules() -> list[Path]:
    return sorted(ENGINE.glob("*.py"))


def imported(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
        elif isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
    return names


def test_the_engine_imports_no_particular_model():
    for path in modules():
        ours = {name for name in imported(path) if name.startswith("scripts")}
        foreign = {name for name in ours if not name.startswith(ALLOWED)}
        assert not foreign, f"{path.name} imports {sorted(foreign)}"


def test_the_engine_never_prints():
    for path in modules():
        calls = [
            node
            for node in ast.walk(ast.parse(path.read_text()))
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "print"
        ]
        assert not calls, f"{path.name} calls print"


def test_train_and_predict_take_the_contracts_parameters():
    for function, protocol in ((train, Train), (predict, Predict)):
        expected = list(inspect.signature(protocol.__call__).parameters)[1:]
        positional = [
            name
            for name, p in inspect.signature(function).parameters.items()
            if p.kind is p.POSITIONAL_OR_KEYWORD
        ]
        assert positional == expected


def test_train_takes_the_schema_dataclass_too(
    tmp_path, make_model, engine_source, engine_origins, trainer_cfg
):
    cfg = OmegaConf.to_object(trainer_cfg(max_epochs=1))
    assert isinstance(cfg, TrainerConfig)

    result = train(
        make_model(), engine_source, engine_origins, cfg, LogTracker(), tmp_path
    )

    assert result.epochs == 1
