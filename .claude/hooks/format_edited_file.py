"""PostToolUse hook: format the file Claude just edited, and report lint problems.

Reads the hook payload (JSON) on stdin. For a .py or .ipynb file inside the
project, runs `ruff format` on it, then `ruff check`. Lint problems are passed
back to Claude as context, not as a block: the file may carry errors that were
there before this edit (another session's notebook, say), and blocking every
edit to it would stop unrelated work. The Stop hook is the one that blocks.
Anything else (other file types, files outside the project) passes silently.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

LINTED_SUFFIXES = {".py", ".ipynb"}
MAX_REPORT_CHARS = 2000


def main() -> int:
    payload = json.load(sys.stdin)
    tool_input = payload.get("tool_input", {})
    path = tool_input.get("file_path") or tool_input.get("notebook_path")
    if not path:
        return 0

    project = Path(os.environ.get("CLAUDE_PROJECT_DIR", Path.cwd())).resolve()
    file = Path(path).resolve()
    if file.suffix not in LINTED_SUFFIXES or project not in file.parents:
        return 0
    if not file.exists():
        return 0

    def ruff(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["uv", "run", "--quiet", "ruff", *args, str(file)],
            cwd=project,
            capture_output=True,
            text=True,
        )

    ruff("format")
    check = ruff("check")
    if check.returncode == 0:
        return 0

    report = f"{check.stdout}{check.stderr}"[:MAX_REPORT_CHARS]
    print(
        json.dumps(
            {
                "hookSpecificOutput": {
                    "hookEventName": "PostToolUse",
                    "additionalContext": (
                        f"ruff check reports problems in {file.relative_to(project)} "
                        "(some may predate your edit; fix the ones in code you "
                        f"changed):\n{report}"
                    ),
                }
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
