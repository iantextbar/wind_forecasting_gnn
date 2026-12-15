"""Command line: ``uv run python -m scripts.silver [--table NAME ...] [--force]``.

``--save-log`` also writes the run's log to ``src/logs/data/silver/`` (or under
``$WIND_GNN_LOG_ROOT``).
"""

from __future__ import annotations

from scripts.silver.build import build_all
from scripts.silver.config import SilverConfig
from scripts.silver.tables import TABLES
from scripts.utils.cli import build_parser, start_run

LOG_STEP = "data/silver"


def main(argv: list[str] | None = None) -> None:
    parser = build_parser("Build the silver layer from bronze.", LOG_STEP)
    parser.add_argument(
        "--table",
        action="append",
        choices=sorted(TABLES),
        help="table to build; repeatable (default: all, in dependency order)",
    )
    args = parser.parse_args(argv)

    paths, run_log = start_run(args)
    build_all(
        TABLES, paths, SilverConfig(), args.table, force=args.force, run_log=run_log
    )


if __name__ == "__main__":
    main()
