"""File operations shared by the layer builds."""

from __future__ import annotations

import shutil
from pathlib import Path


def swap_into_place(staging: Path, target: Path) -> None:
    """Replace ``target`` with the complete staging directory.

    Readers never see a half-written output: the old one stays in place until the
    new one is complete, and is removed only after the swap.
    """
    retired = target.with_name(f".{target.name}.retired")
    shutil.rmtree(retired, ignore_errors=True)

    if target.exists():
        target.rename(retired)
    staging.rename(target)

    shutil.rmtree(retired, ignore_errors=True)
