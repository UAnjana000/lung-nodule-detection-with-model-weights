"""Stop every project process on the instance, then pause it.

Called when the human asks to stop. Killing explicitly matters: pausing with a build still
running loses that build's progress anyway, so the two should happen in that order rather than
relying on the pause to clean up.

    python scripts/stop_remote.py
"""

from __future__ import annotations

import subprocess
import sys


def _machine_id() -> str:
    result = subprocess.run(
        ["jl", "list", "--json"], capture_output=True, text=True, check=False
    )
    import json

    for item in json.loads(result.stdout or "[]"):
        if item.get("name") == "lungscope-l4" and item.get("status") != "Paused":
            return str(item["machine_id"])
    return ""


def main() -> int:
    machine = _machine_id()
    if not machine:
        print("no running lungscope-l4 instance")
        return 0

    # A heredoc-free one-liner; PowerShell quoting has repeatedly mangled inline commands, so
    # every remote command in this repo lives in a file and runs from there.
    script = (
        "pkill -f build_cache; pkill -f pytest; pkill -f lungscope; sleep 2; "
        "ps -eo args | grep -E 'buildcache|build_cache|pytest|lungscope' | grep -v grep | wc -l"
    )
    result = subprocess.run(
        ["jl", "exec", machine, "--", "bash", "-lc", "cd /home/lungscope && " + script],
        capture_output=True,
        text=True,
        check=False,
    )
    remaining = (result.stdout or "").strip().splitlines()
    count = remaining[-1] if remaining else "?"
    print(f"remaining project processes: {count}")

    pause = subprocess.run(
        ["jl", "pause", machine, "--yes"], capture_output=True, text=True, check=False
    )
    lines = (pause.stdout or pause.stderr or "").strip().splitlines()
    print(lines[-1] if lines else "pause returned nothing")
    return 0


if __name__ == "__main__":
    sys.exit(main())
