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
    r"python[0-9.]* .*(build_manifest|build_nodules|train|augment|download_)",
    r"(^|/)pytest .*tests/step",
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


def _run(command: list[str], timeout: int = 300, check: bool = True) -> tuple[int, str, str]:
    """Run a fixed argv (never a shell) and return ``(code, stdout, stderr)``.

    With ``check=True`` a non-zero exit raises :class:`JlError`. The remote commands pass
    ``check=False``, because their output is the diagnosis and a raised exception hides it.
    ``jl`` is refused before a process starts. Google Colab is the only remote compute.
    """
    if command and command[0] == "jl":
        raise JlError(
            "JarvisLabs is retired. jl was not executed. Use python scripts/colab_guard.py."
        )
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
    code, out, err = done.returncode, done.stdout or "", done.stderr or ""
    if check and code != 0:
        detail = (err or out).strip()
        raise JlError(f"`{' '.join(command)}` failed: {detail}")
    return code, out, err


def _jl(args: list[str], timeout: int = 300) -> str:
    """Run `jl ...`, returning stdout and raising on failure."""
    return _run(["jl", *args], timeout=timeout)[1]


def _jl_unchecked(args: list[str], timeout: int = 300) -> tuple[int, str, str]:
    """Run `jl ...` and return its real exit code, stdout and stderr without raising.

    Used for remote commands: a probe that fails on the instance explains itself in stderr, and
    raising would throw that away and report only "exited with code 1".
    """
    return _run(["jl", *args], timeout=timeout, check=False)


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


# Pause and resume are not instantaneous: the API reports `Pausing` / `Resuming` in between,
# and both resume and pause refuse to run against those states. On 2026-11-10 a resume landed
# while the previous call was still pausing, so `ensure` saw `Running` refuse the resume and
# gave up. Waiting the transition out is the only correct answer.
TRANSIENT_STATES = {"pausing": "paused", "resuming": "running"}


def wait_for_steady(timeout: int = 300, interval: int = 5) -> str:
    """Block until the instance is `running`, `paused` or `destroyed`, and return that."""
    deadline = time.monotonic() + timeout
    while True:
        state = current_state()
        if state not in TRANSIENT_STATES:
            return state
        if time.monotonic() > deadline:
            raise JlError(f"instance stuck in {state!r} for {timeout}s")
        time.sleep(interval)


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
    state = wait_for_steady()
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
    state = wait_for_steady()
    if state == "running":
        return machine_id()
    if state == "destroyed":
        raise JlError("the instance is destroyed; recreate it per ENVIRONMENT.md")
    instance_id = machine_id()
    try:
        out = _json(_jl(["resume", instance_id, "--yes", "--json"], timeout=900), "jl resume")
    except JlError as exc:
        # The state can flip to Running between the check above and the call. That is the
        # outcome we wanted, not a failure.
        if "Can only resume a Paused instance" not in str(exc):
            raise
        out = None
    resumed = str((out or {}).get("machine_id") or instance_id)
    print(f"resumed {resumed}", file=sys.stderr)
    return resumed


def _sync_tree(instance_id: str) -> None:
    """Upload the repo to /home/lungscope, flattened one level.

    `jl run` needs rsync on the workstation, which this Windows box does not have, so the tree
    is pushed with `jl upload` instead. That creates <remote>/<dirname>, hence the flatten; a
    stray nested copy would shadow the real one on `PYTHONPATH`.
    """
    tree = Path(__file__).resolve().parents[1]
    # `jl upload` will not create the destination, and a freshly resumed container may not have
    # it yet (only /home survives a pause, and the folder is made by the first upload or by
    # `jl run`). Creating it first is what makes the upload idempotent.
    _jl(
        [
            "exec",
            instance_id,
            "--",
            "bash",
            "-lc",
            "mkdir -p /home/lungscope",
        ],
        timeout=120,
    )
    _jl(["upload", instance_id, str(tree), "/home/lungscope/"], timeout=1800)
    _jl(
        [
            "exec",
            instance_id,
            "--",
            "bash",
            "-lc",
            "if [ -d /home/lungscope/lungscope ]; then "
            "cp -a /home/lungscope/lungscope/. /home/lungscope/ && "
            "rm -rf /home/lungscope/lungscope; fi",
        ],
        timeout=600,
    )


def remote_run(instance_id: str, script: str, script_args: list[str], poll: int = 15) -> int:
    """Run one of the remote scripts on the instance and return its exit code.

    The tree is uploaded first, so the gate tests the code that is in the repo right now.
    """
    _sync_tree(instance_id)
    script_args_q = " ".join(shlex.quote(a) for a in script_args)
    inner = f"cd /home/lungscope && bash {script} {script_args_q}"
    code, out, err = _jl_unchecked(
        ["exec", instance_id, "--", "bash", "-lc", inner], timeout=6 * 3600
    )
    # Both streams are printed: a gate's failure text usually arrives on stderr, and the
    # caller needs the real exit code so `_with_pause` can report PASSED/FAILED honestly.
    if out.strip():
        print(out.strip())
    if err.strip():
        print(err.strip(), file=sys.stderr)
    return code


def remote_exec(instance_id: str, command: str, timeout: int = 3600, upload: bool = False) -> int:
    """Run one shell command on the instance, then pause it.

    This is the escape hatch for the small ad-hoc questions that would otherwise tempt a raw
    `jl exec` (a row count, a file listing, a single script). It exists because the raw form is
    the one path that bypasses resume-then-pause: every `jl exec` in this build's first session
    left the instance Running, and each wake-up bills a minimum of about Rs 0.73 even when the
    command takes a second. Going through here makes the cheap thing the safe thing.

    By default nothing is uploaded, so an inspection command runs against the tree already on
    the instance and does not pay to copy 200 MB to read one number. Pass ``upload=True`` when
    the command uses code that changed or is new. The command runs under `bash -lc`, so
    `scripts/remote_env.sh` can be sourced the normal way.
    """
    if upload:
        _sync_tree(instance_id)
    inner = f"cd /home/lungscope && {command}"
    code, out, err = _jl_unchecked(
        ["exec", instance_id, "--", "bash", "-lc", inner], timeout=timeout
    )
    if out.strip():
        print(out.strip())
    if err.strip():
        print(err.strip(), file=sys.stderr)
    return code


def _with_pause(instance_id: str, body) -> int:
    """Run `body`, then pause whatever happened. Never leaves the GPU billing.

    The id is re-read before pausing rather than reusing ``instance_id``: a resume upstream in
    this same call can hand back a new machine id, and pausing the old one is exactly the bug
    that left instances Running under ids nobody was watching (570081 -> 570199 -> ... -> 570206
    on 2026-11-10). Whatever is on the account now is what gets parked.

    If ``body`` *raised*, the instance is paused unconditionally. A command that died cannot have
    left legitimate work behind, and on 2026-11-10 a failed upload left two ``scp`` children
    whose command lines matched the work patterns, so the guard declined to pause and the GPU
    kept billing. The busy check therefore only guards the success path, where a real worker
    (a cache build, a training run) might legitimately still be alive.
    """
    code = 1
    failed = False
    try:
        code = body(instance_id)
        failed = code != 0
    except JlError as exc:
        print(f"error: {exc}", file=sys.stderr)
        code = 1
        failed = True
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
        if busy and not failed:
            print(
                f"NOT pausing {live_id}: {info['proc_count']} process(es) still running "
                f"(gpu {info['gpu_util']:.0f}%) even though the command succeeded. Stop them, "
                f"then run `python scripts/idle_guard.py pause`.",
                file=sys.stderr,
            )
        else:
            if busy and failed:
                print(
                    f"command failed; pausing {live_id} anyway (the "
                    f"{info['proc_count']} matching process(es) are leftovers, not work)",
                    file=sys.stderr,
                )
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
    run_exec.add_argument(
        "--upload",
        action="store_true",
        help="sync the repo first; needed when the command uses new or changed code",
    )

    gate = sub.add_parser("gate", help="ensure -> remote gate NN -> always pause")
    gate.add_argument("step")
    gate.add_argument("--poll", type=int, default=15)

    job = sub.add_parser("job", help="ensure -> remote job -> always pause")
    job.add_argument("module")
    job.add_argument("args", nargs=argparse.REMAINDER)

    watch = sub.add_parser("watch", help="pause as soon as the instance is idle")
    watch.add_argument("--interval", type=int, default=30)
    watch.add_argument("--once", action="store_true")

    pull = sub.add_parser(
        "pull", help="ensure -> download a remote path -> always pause"
    )
    pull.add_argument("remote_path", help="absolute path on the instance")
    pull.add_argument("local_path", help="where to put it on this workstation")
    pull.add_argument(
        "--recursive", action="store_true", help="download a directory"
    )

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
                return remote_exec(
                    _instance_id, args.shell_command, args.timeout, upload=args.upload
                )

            return _with_pause(instance_id, run_one)

        if args.command == "pull":
            instance_id = ensure()

            def run_pull(_instance_id: str) -> int:
                # Same reason as `exec`: a raw `jl download` leaves the instance Running.
                # The destination is made first because `jl download` will not create it.
                Path(args.local_path).parent.mkdir(parents=True, exist_ok=True)
                argv = ["download", _instance_id, args.remote_path, args.local_path]
                if args.recursive:
                    argv.append("--recursive")
                _jl(argv, timeout=3600)
                print(f"pulled {args.remote_path} -> {args.local_path}")
                return 0

            return _with_pause(instance_id, run_pull)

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
