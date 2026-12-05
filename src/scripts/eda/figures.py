"""Plotly setup and figure export for the EDA notebooks.

Notebooks are committed with their outputs. GitHub's notebook preview does not run
JavaScript, so interactive plotly figures appear blank there; the renderer below
also embeds a static PNG that GitHub can show. Exports go to
``<data root>/figures/<layer>/<notebook>/`` (gitignored, rebuilt by rerunning).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import plotly.graph_objects as go
import plotly.io as pio

from scripts.utils.paths import DataPaths

# notebook_connected loads plotly.js from a CDN instead of embedding ~4 MB in every
# notebook; +png adds the static copy for GitHub.
NOTEBOOK_RENDERER = "notebook_connected+png"
TEMPLATE = "plotly_white"
DEFAULT_FORMATS = ("html", "png")
PNG_SCALE = 2


def configure_plotly() -> None:
    """Set the renderer and template used by every notebook."""
    pio.renderers.default = NOTEBOOK_RENDERER
    pio.templates.default = TEMPLATE


def figure_dir(paths: DataPaths, layer: str, notebook: str) -> Path:
    """Folder of one notebook's exports, e.g. ``figures/bronze/01_time_conventions``."""
    return paths.figures / layer / notebook


def save_figure(
    fig: go.Figure,
    paths: DataPaths,
    layer: str,
    notebook: str,
    name: str,
    formats: Sequence[str] = DEFAULT_FORMATS,
) -> list[Path]:
    """Write ``fig`` as ``<name>.<format>`` for each format; returns the files.

    HTML keeps interactivity and references plotly.js from a CDN to stay small.
    PNG needs ``kaleido`` and a Chrome install.
    """
    out_dir = figure_dir(paths, layer, notebook)
    out_dir.mkdir(parents=True, exist_ok=True)

    written = []
    for fmt in formats:
        target = out_dir / f"{name}.{fmt}"
        if fmt == "html":
            fig.write_html(target, include_plotlyjs="cdn")
        else:
            fig.write_image(target, scale=PNG_SCALE)
        written.append(target)

    return written
