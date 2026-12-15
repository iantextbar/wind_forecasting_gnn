"""Command line: ``uv run python -m scripts.bronze [--source NAME ...] [--force]``.

``--save-log`` also writes the run's log to ``src/logs/data/bronze/`` (or under
``$WIND_GNN_LOG_ROOT``).
"""

from __future__ import annotations

from scripts.bronze.build import build_all
from scripts.bronze.specs import SOURCES
from scripts.utils.cli import build_parser, start_run

LOG_STEP = "data/bronze"


def main(argv: list[str] | None = None) -> None:
    parser = build_parser("Build the bronze layer from raw files.", LOG_STEP)
    parser.add_argument(
        "--source",
        action="append",
        choices=sorted(SOURCES),
        help="source to build; repeatable (default: all)",
    )
    args = parser.parse_args(argv)

    paths, run_log = start_run(args)
    build_all(SOURCES, paths, args.source, force=args.force, run_log=run_log)


if __name__ == "__main__":
    main()
