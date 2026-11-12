"""Stop every project process on the instance, then pause it.

Called when the human asks to stop. Killing explicitly matters: pausing with a build still
running loses that build's progress anyway, so the two should happen in that order rather than
relying on the pause to clean up.

Every remote command goes through :mod:`scripts.idle_guard`, which resumes the instance, runs
the command, and pauses it again even on failure. Nothing here calls ``jl exec`` directly --
``tests/step01/local/test_idle_policy.py`` enforces that, because an unguarded call is exactly
how an instance is left billing after the work is done.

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


def _guard(*args: str) -> subprocess.CompletedProcess[str]:
    """Run one ``idle_guard`` subcommand, guarding the instance for us."""
    return subprocess.run(
        [sys.executable, "scripts/idle_guard.py", *args],
        capture_output=True,
        text=True,
        check=False,
    )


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
    result = _guard("exec", f"cd /home/lungscope && {script}", "--timeout", "300")
    remaining = (result.stdout or "").strip().splitlines()
    count = remaining[-1] if remaining else "?"
    print(f"remaining project processes: {count}")

    # `exec` already pauses on the way out; `pause` is idempotent and covers the case where it
    # did not, so the instance is never left billing because of a crash mid-command.
    pause = _guard("pause")
    lines = (pause.stdout or pause.stderr or "").strip().splitlines()
    print(lines[-1] if lines else "pause returned nothing")
    return 0


if __name__ == "__main__":
    sys.exit(main())
