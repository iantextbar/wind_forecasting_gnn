"""Command line: ``uv run python -m scripts.gold [--force] [--save-log]``.

``--save-log`` also writes the run's log to ``src/logs/data/gold/`` (or under
``$WIND_GNN_LOG_ROOT``).
"""

from __future__ import annotations

from scripts.gold.build import build_gold
from scripts.silver.config import SilverConfig
from scripts.utils.cli import build_parser, start_run

LOG_STEP = "data/gold"


def main(argv: list[str] | None = None) -> None:
    parser = build_parser("Build the gold layer from silver.", LOG_STEP)
    args = parser.parse_args(argv)

    paths, run_log = start_run(args)
    build_gold(paths, SilverConfig(), force=args.force, run_log=run_log)


if __name__ == "__main__":
    main()
