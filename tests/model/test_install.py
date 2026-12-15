"""Install checks: torch-free imports, PyG without compiled extensions, tracker."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import polars as pl
import torch

from scripts.engine.tracker import LogTracker

TORCH_FREE = (
    "scripts.loader",
    "scripts.loader.view",
    "scripts.loader.ranges",
    "scripts.loader.stats",
    "scripts.loader.calendar",
    "scripts.loader.synthetic",
    "scripts.evaluation",
    "scripts.evaluation.base",
    "scripts.models",
    "scripts.models.fitted",
    "scripts.models.fitted.base",
    "scripts.engine.tracker",
    "scripts.conf",
)


def test_numpy_side_imports_without_torch():
    # torch set to None in sys.modules makes any `import torch` raise.
    code = (
        "import sys, importlib; sys.modules['torch'] = None\n"
        f"for name in {TORCH_FREE!r}: importlib.import_module(name)\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )

    assert result.returncode == 0, result.stderr


def test_torch_geometric_without_compiled_extensions():
    import torch_geometric.typing as pyg_typing
    from torch_geometric.nn import GATv2Conv

    for extension in ("pyg_lib", "torch_scatter", "torch_sparse"):
        assert importlib.util.find_spec(extension) is None
    assert not pyg_typing.WITH_PYG_LIB and not pyg_typing.WITH_TORCH_SCATTER

    layer = GATv2Conv(4, 3, heads=2, edge_dim=2)
    x = torch.randn(5, 4, requires_grad=True)
    index = torch.tensor([[0, 1, 2, 3, 4, 0], [0, 1, 2, 3, 4, 1]])
    out = layer(x, index, torch.randn(6, 2))
    out.sum().backward()

    assert out.shape == (5, 6) and torch.isfinite(x.grad).all()


def test_log_tracker_records_every_call(tmp_path: Path):
    tracker = LogTracker()

    tracker.start("key", {"model": "toy"}, {"seed": 0})
    tracker.log({"loss": 0.5}, step=1)
    tracker.summary({"best_epoch": 1})
    tracker.table("metrics", pl.DataFrame({"h": [1], "rmse": [0.1]}))
    tracker.artifact(tmp_path, "model-key", "model", ["latest"], {"epoch": 1})
    tracker.finish(ok=True)

    kinds = [kind for kind, _ in tracker.events]
    assert kinds == ["start", "log", "summary", "table", "artifact", "finish"]
    assert tracker.events[1][1] == {"metrics": {"loss": 0.5}, "step": 1}
