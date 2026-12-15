"""What every command-line entry point shares: its common flags and the start of a
run (logging and data paths).
"""

from __future__ import annotations

import argparse
import logging

from scripts.utils.log import new_log_file, setup_logging
from scripts.utils.paths import DATA_ROOT_ENV_VAR, DataPaths, resolve_log_root

logger = logging.getLogger(__name__)


def build_parser(
    description: str, log_step: str, *, force_flag: bool = True
) -> argparse.ArgumentParser:
    """A parser with ``--data-root``, ``--verbose``, ``--save-log`` and, for builds
    that skip what is up to date, ``--force``. ``log_step`` is the folder of the
    saved logs under the log root (D-029). Add the entry point's own flags to it.
    """
    parser = argparse.ArgumentParser(description=description)
    if force_flag:
        parser.add_argument(
            "--force", action="store_true", help="rebuild even if up to date"
        )
    parser.add_argument(
        "--data-root", help=f"data root (default: ${DATA_ROOT_ENV_VAR}, else src/data)"
    )
    parser.add_argument("--verbose", action="store_true", help="log debug messages")
    parser.add_argument(
        "--save-log",
        action="store_true",
        help=f"also save the full log (DEBUG) under <log root>/{log_step}/",
    )
    parser.set_defaults(log_step=log_step)

    return parser


def start_run(args: argparse.Namespace) -> tuple[DataPaths, str | None]:
    """Set up logging as the flags of :func:`build_parser` ask.

    Returns the data paths and the saved log's name relative to the log root (None
    without ``--save-log``), which outputs record in their metadata.
    """
    log_root = resolve_log_root()
    log_file = new_log_file(log_root, args.log_step) if args.save_log else None
    setup_logging(logging.DEBUG if args.verbose else logging.INFO, log_file)

    paths = DataPaths.resolve(args.data_root)
    logger.info("data root: %s", paths.root)
    if log_file is None:
        return paths, None

    logger.info("saving log to %s", log_file)
    return paths, log_file.relative_to(log_root).as_posix()
