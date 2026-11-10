"""Keep the Jarvis instance paused unless something is actually using it.

The L4 bills at Rs 41.31/hr whether or not a job is running, and the 600 GB data filesystem
cannot be attached to a CPU VM, so "run it on something cheaper" is not available. The only
lever left is to hold the instance for the minutes it works and not for the hours in between.
This script is that lever, so the pause does not depend on anyone remembering it.

    python scripts/idle_guard.py status
    python scripts/idle_guard.py probe             # what is running on it right now
    python scripts/idle_guard.py pause             # park it (idempotent)
    python scripts/idle_guard.py ensure            # resume if parked; prints the machine_id
    python scripts/idle_guard.py exec "<cmd>"      # ensure -> one shell command -> always pause
    python scripts/idle_guard.py guard -- <cmd>    # ensure -> local command -> always pause
    python scripts/idle_guard.py gate 03           # ensure -> remote gate 03 -> always pause
    python scripts/idle_guard.py job <module> ...  # ensure -> remote job -> always pause
    python scripts/idle_guard.py watch             # pause as soon as nothing is running

Every command except `ensure` ends with the instance paused. `exec`, `guard`, `gate` and `job`
pause in a `finally`, so a failing gate or a crashed training run cannot leave the GPU billing.
That is the leak this script closes: on 2026-11-10 the instance ran 3 hours for one CPU manifest
build and no GPU work at all, and raw `jl exec` kept it up for a whole session of one-second
inspection commands -- each wake returning a new machine_id that billed a minimum. `exec` is the
safe form of `jl exec`; use it rather than the raw command.

Standard library only: the workstation installs no ML packages (see JARVIS.md).
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

INSTANCE_ENV = "JL_INSTANCE"
DEFAULT_NAME = "lungscope-l4"

# A GPU job counts as "in use" above this utilisation, or when a tracked process is alive.
GPU_BUSY_PERCENT = 10

# Patterns that mean real work is happening. Deliberately specific: the probe's own command
# line contains the word "lungscope", so a loose pattern would always match itself.
WORK_PATTERNS = (
    r"python[0-9.]* -m lungscope",
    r"python[0-9.]* -m pytest",
    r"python[0-9.]* .*(build_manifest|train|augment|download_)",
    r"pytest .*tests/step",
)

PROBE = r"""
set -u
cd /home/lungscope 2>/dev/null || true
if [ -f scripts/remote_env.sh ]; then . scripts/remote_env.sh >/dev/null 2>&1 || true; fi
util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -n1)
mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n1)
procs=$(ps -eo pid=,args= 2>/dev/null | grep -E '__PATTERNS__' | grep -v grep \
  | grep -v idle_guard | grep -v 'bash -c' || true)
count=$(printf '%s' "$procs" | grep -c . || true)
echo "GPU_UTIL=${util:-0}"
echo "GPU_MEM=${mem:-0}"
echo "PROC_COUNT=${count:-0}"
"""


class JlError(RuntimeError):
    """A `jl` call failed, or printed something that could not be read."""


def _run(command: list[str], timeout: int = 300) -> str:
    """Run a fixed argv (never a shell) and return stdout, raising on a non-zero exit."""
    try:
        done = subprocess.run(  # noqa: S603 - fixed argv, no shell
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            encoding="utf-8",
            errors="replace",
        )
    except FileNotFoundError as exc:
        raise JlError("the `jl` CLI is not on PATH") from exc
    except subprocess.TimeoutExpired as exc:
        raise JlError(f"`{' '.join(command)}` timed out after {timeout}s") from exc
    if done.returncode != 0:
        detail = (done.stderr or done.stdout).strip()
        raise JlError(f"`{' '.join(command)}` failed: {detail}")
    return done.stdout


def _jl(args: list[str], timeout: int = 300) -> str:
    return _run(["jl", *args], timeout=timeout)


def _json(text: str, what: str):
    body = text.strip()
    if not body:
        raise JlError(f"{what} printed nothing")
    try:
        return json.loads(body)
    except json.JSONDecodeError as exc:
        raise JlError(f"{what} did not print JSON: {body[:200]}") from exc


def instances() -> list:
    """Every instance on the account."""
    data = _json(_jl(["list", "--json"]), "jl list")
    return data if isinstance(data, list) else [data]


def resolve() -> dict:
    """The instance this build owns: `$JL_INSTANCE`, else the one named `lungscope-l4`."""
    wanted = (os.environ.get(INSTANCE_ENV) or "").strip()
    found = instances()
    if wanted:
        for row in found:
            if str(row.get("machine_id")) == wanted:
                return row
        raise JlError(
            f"{INSTANCE_ENV}={wanted} is not among {[r.get('machine_id') for r in found]}"
        )
    for row in found:
        if row.get("name") == DEFAULT_NAME:
            return row
    if len(found) == 1:
        return found[0]
    raise JlError(
        f"cannot tell which instance is ours ({len(found)} found); "
        f"set {INSTANCE_ENV} to a machine_id"
    )


def current_state() -> str:
    """`running`, `paused` or `destroyed`, lower-cased."""
    return str(resolve().get("status", "unknown")).strip().lower()


def machine_id() -> str:
    return str(resolve()["machine_id"])


def _num(value) -> float:
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return 0.0


def probe(instance_id: str) -> dict:
    """Ask the instance what it is doing. Only valid while it is running."""
    script = PROBE.replace("__PATTERNS__", "|".join(WORK_PATTERNS))
    out = _jl(["exec", instance_id, "--", "bash", "-c", script])
    fields: dict[str, str] = {}
    for line in out.splitlines():
        key, sep, value = line.partition("=")
        if sep and key.isupper():
            fields[key.strip()] = value.strip()
    return {
        "gpu_util": _num(fields.get("GPU_UTIL")),
        "gpu_mem_mb": _num(fields.get("GPU_MEM")),
        "proc_count": int(_num(fields.get("PROC_COUNT"))),
    }


def is_busy(instance_id: str) -> tuple[bool, dict]:
    """True when a tracked process is alive or the GPU is working."""
    info = probe(instance_id)
    busy = info["proc_count"] > 0 or info["gpu_util"] >= GPU_BUSY_PERCENT
    return busy, info


def pause(quiet: bool = False) -> str:
    """Park the instance. Idempotent: pausing a paused instance is not an error.

    ``jl pause`` itself refuses an instance that is not Running, and the state can change
    between :func:`current_state` and the call (a watcher, or the CLI's own idle timer), so a
    "must be Running" answer is treated as "already parked" rather than a failure.
    """
    state = current_state()
    if state != "running":
        if not quiet:
            print(f"already {state}; nothing to pause")
        return state
    instance_id = machine_id()
    try:
        _jl(["pause", instance_id, "--yes", "--json"])
    except JlError as exc:
        if "must be Running" not in str(exc):
            raise
        if not quiet:
            print(f"already paused ({instance_id})")
        return "paused"
    if not quiet:
        print(f"paused {instance_id}")
    return "paused"


def ensure() -> str:
    """Bring the instance up if needed; return the machine_id (resume may return a new one)."""
    state = current_state()
    if state == "running":
        return machine_id()
    if state == "destroyed":
        raise JlError("the instance is destroyed; recreate it per ENVIRONMENT.md")
    instance_id = machine_id()
    out = _json(_jl(["resume", instance_id, "--yes", "--json"], timeout=900), "jl resume")
    resumed = str((out or {}).get("machine_id") or instance_id)
    print(f"resumed {resumed}", file=sys.stderr)
    return resumed


def remote_run(instance_id: str, script: str, script_args: list[str], poll: int = 15) -> int:
    """Run one of the remote scripts on the instance and return its exit code.

    `jl run` needs rsync on the workstation, which this Windows box does not have, so the tree
    is uploaded with `jl upload` (tar-free, rsync-free) and the script is run with `jl exec`.
    Both are wrapped in the same resume-then-pause lifecycle, so the fallback does not leak the
    GPU either.
    """
    tree = Path(__file__).resolve().parents[1]
    _jl(["upload", instance_id, str(tree), "/home/lungscope/"], timeout=1800)
    # `jl upload` of a directory creates <remote>/<dirname>, so flatten it the way
    # scripts/jarvis_bootstrap.sh does; otherwise the scripts land one level too deep.
    script_args_q = " ".join(shlex.quote(a) for a in script_args)
    inner = (
        "set -e; "
        "if [ -d /home/lungscope/lungscope ]; then "
        "cp -a /home/lungscope/lungscope/. /home/lungscope/ && rm -rf /home/lungscope/lungscope; fi; "
        f"cd /home/lungscope && bash {script} {script_args_q}"
    )
    out = _jl(["exec", instance_id, "--", "bash", "-lc", inner], timeout=6 * 3600)
    print(out.strip())
    return 0


def remote_exec(instance_id: str, command: str, timeout: int = 3600) -> int:
    """Run one shell command on the instance, then pause it.

    This is the escape hatch for the small ad-hoc questions that would otherwise tempt a raw
    `jl exec` (a row count, a file listing, a single script). It exists because the raw form is
    the one path that bypasses resume-then-pause: every `jl exec` in this build's first session
    left the instance Running, and each wake-up bills a minimum of about Rs 0.73 even when the
    command takes a second. Going through here makes the cheap thing the safe thing.

    No upload: it runs against the tree already on the instance, which is what an inspection
    command wants and avoids copying 200 MB to read one number. Use `job` or `gate` when the
    code itself changed. The command runs under `bash -lc`, so `scripts/remote_env.sh` can be
    sourced the normal way.
    """
    inner = f"cd /home/lungscope && {command}"
    out = _jl(["exec", instance_id, "--", "bash", "-lc", inner], timeout=timeout)
    print(out.strip())
    return 0


def _with_pause(instance_id: str, body) -> int:
    """Run `body`, then pause whatever happened. Never leaves the GPU billing.

    The id is re-read before pausing rather than reusing ``instance_id``: a resume upstream in
    this same call can hand back a new machine id, and pausing the old one is exactly the bug
    that left instances Running under ids nobody was watching (570081 -> 570199 -> ... -> 570206
    on 2026-11-10). Whatever is on the account now is what gets parked.
    """
    code = 1
    try:
        code = body(instance_id)
    except JlError as exc:
        print(f"error: {exc}", file=sys.stderr)
        code = 1
    finally:
        try:
            live_id = machine_id()
        except JlError as exc:
            print(f"could not resolve the instance before pausing: {exc}", file=sys.stderr)
            live_id = instance_id
        try:
            busy, info = is_busy(live_id)
        except JlError as exc:
            print(f"could not probe before pausing: {exc}", file=sys.stderr)
            busy = False
            info = {"proc_count": 0, "gpu_util": 0.0}
        if busy:
            print(
                f"NOT pausing {live_id}: {info['proc_count']} process(es) still running "
                f"(gpu {info['gpu_util']:.0f}%). Stop them, then run "
                f"`python scripts/idle_guard.py pause`.",
                file=sys.stderr,
            )
        else:
            pause()
    return code


def cmd_watch(interval: int, once: bool) -> int:
    """Pause as soon as the instance is idle; stay out of the way while it works."""
    while True:
        state = current_state()
        if state == "running":
            busy, info = is_busy(machine_id())
            if not busy:
                print(
                    f"idle (gpu {info['gpu_util']:.0f}%, {info['proc_count']} processes) -> pausing"
                )
                pause()
                return 0
            print(f"busy (gpu {info['gpu_util']:.0f}%, {info['proc_count']} processes)")
        else:
            print(f"{state}; nothing to do")
            if once:
                return 0
        if once:
            return 0
        time.sleep(interval)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("status", help="status, machine_id, cost and runtime")
    sub.add_parser("probe", help="what is running on the instance right now")
    sub.add_parser("pause", help="pause; idempotent")
    sub.add_parser("ensure", help="resume if paused; print the machine_id")

    guard = sub.add_parser("guard", help="ensure -> run a local command -> always pause")
    guard.add_argument("rest", nargs=argparse.REMAINDER)

    run_exec = sub.add_parser("exec", help="ensure -> run one shell command -> always pause")
    # NOT named `command`: the subparser already uses `dest="command"` for the subcommand
    # name, and a positional of the same name would overwrite it with the shell text.
    run_exec.add_argument("shell_command", help="shell command, run under bash -lc")
    run_exec.add_argument("--timeout", type=int, default=3600)

    gate = sub.add_parser("gate", help="ensure -> remote gate NN -> always pause")
    gate.add_argument("step")
    gate.add_argument("--poll", type=int, default=15)

    job = sub.add_parser("job", help="ensure -> remote job -> always pause")
    job.add_argument("module")
    job.add_argument("args", nargs=argparse.REMAINDER)

    watch = sub.add_parser("watch", help="pause as soon as the instance is idle")
    watch.add_argument("--interval", type=int, default=30)
    watch.add_argument("--once", action="store_true")

    args = parser.parse_args(argv)

    try:
        if args.command == "status":
            row = resolve()
            print(
                json.dumps(
                    {
                        "machine_id": row.get("machine_id"),
                        "name": row.get("name"),
                        "status": row.get("status"),
                        "cost_inr": row.get("cost"),
                        "runtime": row.get("runtime"),
                        "region": row.get("region"),
                        "gpu": row.get("gpu_type"),
                        "fs_id": row.get("fs_id"),
                    },
                    indent=2,
                )
            )
            return 0

        if args.command == "pause":
            pause()
            return 0

        if args.command == "ensure":
            print(ensure())
            return 0

        if args.command == "probe":
            if current_state() != "running":
                print(json.dumps({"state": current_state(), "busy": False}, indent=2))
                return 0
            busy, info = is_busy(machine_id())
            print(json.dumps({"busy": busy, **info}, indent=2))
            return 0

        if args.command == "watch":
            return cmd_watch(args.interval, args.once)

        if args.command == "guard":
            rest = [a for a in args.rest if a != "--"]
            if not rest:
                print("guard needs a command: idle_guard.py guard -- <cmd...>", file=sys.stderr)
                return 2
            instance_id = ensure()
            os.environ[INSTANCE_ENV] = instance_id

            def body(_instance_id: str) -> int:
                return subprocess.run(rest, env=os.environ).returncode  # noqa: S603

            return _with_pause(instance_id, body)

        if args.command == "gate":
            instance_id = ensure()

            def run_gate(_instance_id: str) -> int:
                return remote_run(
                    _instance_id, "scripts/run_gate.sh", [str(args.step)], args.poll
                )

            return _with_pause(instance_id, run_gate)

        if args.command == "exec":
            instance_id = ensure()

            def run_one(_instance_id: str) -> int:
                return remote_exec(_instance_id, args.shell_command, args.timeout)

            return _with_pause(instance_id, run_one)

        if args.command == "job":
            instance_id = ensure()
            extra = [a for a in args.args if a != "--"]

            def run_job(_instance_id: str) -> int:
                return remote_run(
                    _instance_id, "scripts/remote_job.sh", [args.module, *extra]
                )

            return _with_pause(instance_id, run_job)
    except JlError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
