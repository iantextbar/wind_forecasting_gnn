"""Stop hook: Claude may not end its turn while lint or tests fail.

Runs `ruff check` on the Python files and notebooks changed in the working tree
and the test suite (stopping at the first failure). If either fails, the hook
returns {"decision": "block"} with the output, so Claude keeps working on it.

It blocks only once per turn: when Claude Code reports that the stop hook has
already fired (`stop_hook_active`), the hook lets Claude stop and only reports.
Otherwise a failure Claude cannot fix (for example, one left by another session
in the same working tree) would loop forever.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

LINTED_SUFFIXES = (".py", ".ipynb")
PYTEST_TIMEOUT_S = 240
MAX_REPORT_CHARS = 4000


def changed_files(project: Path) -> list[str]:
    """Modified, added and untracked .py/.ipynb paths, relative to the project."""
    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=project,
        capture_output=True,
        text=True,
    ).stdout
    paths = []
    for line in status.splitlines():
        if line[:2].strip() == "D":
            continue
        path = line[3:].split(" -> ")[-1].strip('"')
        if path.endswith(LINTED_SUFFIXES) and (project / path).exists():
            paths.append(path)
    return paths


def main() -> int:
    payload = json.load(sys.stdin)
    project = Path(os.environ.get("CLAUDE_PROJECT_DIR", Path.cwd())).resolve()

    files = changed_files(project)
    if not files:
        # A chat-only turn, or one that changed nothing checkable: nothing to verify.
        return 0

    problems = []
    lint = subprocess.run(
        ["uv", "run", "--quiet", "ruff", "check", *files],
        cwd=project,
        capture_output=True,
        text=True,
    )
    if lint.returncode != 0:
        problems.append(f"ruff check:\n{lint.stdout}{lint.stderr}")

    try:
        tests = subprocess.run(
            ["uv", "run", "--quiet", "pytest", "-x", "-q", "--no-header"],
            cwd=project,
            capture_output=True,
            text=True,
            timeout=PYTEST_TIMEOUT_S,
        )
        if tests.returncode != 0:
            problems.append(f"pytest:\n{tests.stdout[-MAX_REPORT_CHARS:]}")
    except subprocess.TimeoutExpired:
        problems.append(f"pytest did not finish within {PYTEST_TIMEOUT_S} s")

    if not problems:
        return 0

    report = "\n\n".join(problems)[-MAX_REPORT_CHARS:]
    if payload.get("stop_hook_active"):
        print(json.dumps({"systemMessage": f"Checks still failing:\n{report}"}))
        return 0

    print(
        json.dumps(
            {
                "decision": "block",
                "reason": (
                    "Lint or tests fail. Fix them before finishing, or tell the "
                    "user why they cannot be fixed here (for example, another "
                    f"session's unfinished work).\n\n{report}"
                ),
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
