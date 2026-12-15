"""The shared start of a run, and each entry point passing its flags on."""

import importlib

import pytest

from scripts.utils.cli import build_parser, start_run
from scripts.utils.paths import LOG_ROOT_ENV_VAR


def test_a_saved_log_is_named_relative_to_the_log_root(
    tmp_path, monkeypatch, restore_logging
):
    monkeypatch.setenv(LOG_ROOT_ENV_VAR, str(tmp_path / "logs"))
    args = build_parser("toy", "data/toy").parse_args(
        ["--data-root", str(tmp_path), "--save-log"]
    )

    paths, run_log = start_run(args)

    assert paths.root == tmp_path.resolve()
    assert run_log.startswith("data/toy/") and (tmp_path / "logs" / run_log).is_file()


def test_no_log_is_saved_unless_asked(tmp_path, monkeypatch, restore_logging):
    monkeypatch.setenv(LOG_ROOT_ENV_VAR, str(tmp_path / "logs"))
    args = build_parser("toy", "data/toy").parse_args(["--data-root", str(tmp_path)])

    assert start_run(args)[1] is None
    assert not (tmp_path / "logs").exists()


@pytest.mark.parametrize(
    ("layer", "build", "selection"),
    [
        ("bronze", "build_all", ["--source", "sigel_parques"]),
        ("silver", "build_all", ["--table", "nodes"]),
        ("gold", "build_gold", []),
    ],
)
def test_entry_points_pass_their_flags_on(
    tmp_path, monkeypatch, restore_logging, layer, build, selection
):
    module = importlib.import_module(f"scripts.{layer}.__main__")
    calls = []
    monkeypatch.setattr(module, build, lambda *args, **kwargs: calls.append(kwargs))

    module.main(["--data-root", str(tmp_path), "--force", *selection])

    assert calls == [{"force": True, "run_log": None}]
