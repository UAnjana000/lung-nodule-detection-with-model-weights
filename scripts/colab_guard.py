"""Guard every Google Colab session so no CPU or GPU runtime is left billing.

Mirrors ``scripts/idle_guard.py`` for the Colab compute handover:

    python scripts/colab_guard.py status
    python scripts/colab_guard.py stop-all
    python scripts/colab_guard.py exec "nvidia-smi" --gpu L4
    python scripts/colab_guard.py gate 06
    python scripts/colab_guard.py job lungscope.train.segmenter -- --config configs/segmenter.yaml

Every ``exec``, ``gate``, and ``job`` allocates an isolated session state file
(``~/.config/colab-cli/guard_<name>.json``), uploads a clean source archive and
(optionally) ``%APPDATA%\\rclone\\rclone.conf`` outside the repo, streams the command
output live, and tears down both the local session and the server-side assignment
inside a ``finally`` block. Standard library only.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

SKIP_TOP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    "data",
    "datasets",
    "runs",
    "checkpoints",
    "storage",
    "uploads",
    "wandb",
}
SKIP_NAMES = {
    ".env",
    "rclone.conf",
    "colab_token.txt",
    "gdrive_client.txt",
    "LUNGSCOPE_GOAL.txt",
}
SKIP_SUFFIXES = {
    ".dcm",
    ".mhd",
    ".raw",
    ".zraw",
    ".nii",
    ".gz",
    ".npz",
    ".npy",
    ".h5",
    ".zip",
    ".tar",
    ".pyc",
    ".pyo",
}


class ColabGuardError(RuntimeError):
    """A ``colab`` CLI invocation failed."""


def find_colab_exe() -> str:
    """Locate ``colab`` on PATH or in the standard Python 3.13 user Scripts directory."""
    found = shutil.which("colab")
    if found:
        return found
    appdata = os.environ.get("APPDATA", "")
    candidates = [
        Path(appdata) / "Python" / "Python313" / "Scripts" / "colab.exe",
        Path.home() / "AppData" / "Roaming" / "Python" / "Python313" / "Scripts" / "colab.exe",
    ]
    for path in candidates:
        if path.is_file():
            return str(path)
    raise ColabGuardError("colab CLI executable not found on PATH or APPDATA Scripts")


def _state_file(session_name: str) -> Path:
    cfg_dir = Path.home() / ".config" / "colab-cli"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    return cfg_dir / f"guard_{session_name}.json"


def _colab_argv(state_file: Path | None, *args: str) -> list[str]:
    argv = [find_colab_exe(), "--auth=oauth2"]
    if state_file is not None:
        argv.extend(["--config", str(state_file)])
    argv.extend(args)
    return argv


def _run_capture(argv: list[str], timeout: int = 600, check: bool = True) -> tuple[int, str, str]:
    try:
        done = subprocess.run(  # noqa: S603 - fixed argv
            argv,
            capture_output=True,
            text=True,
            timeout=timeout,
            encoding="utf-8",
            errors="replace",
        )
    except subprocess.TimeoutExpired as exc:
        if check:
            raise ColabGuardError(f"`{' '.join(argv[:5])} ...` timed out after {timeout}s") from exc
        return -1, "", f"TimeoutExpired after {timeout}s"
    if check and done.returncode != 0:
        detail = (done.stderr or done.stdout or "").strip()
        raise ColabGuardError(f"`{' '.join(argv[:5])} ...` failed ({done.returncode}): {detail}")
    return done.returncode, done.stdout or "", done.stderr or ""


def usage_text() -> str:
    _, out, _ = _run_capture(_colab_argv(None, "usage"), timeout=25)
    return out.strip()


def sessions_text() -> str:
    _, out, _ = _run_capture(_colab_argv(None, "sessions"), timeout=120)
    return out.strip()


def unassign_endpoint(endpoint: str) -> None:
    """Ensure a server-side endpoint is unassigned even if local session state was lost."""
    if not endpoint:
        return
    code = (
        "import sys\n"
        "from colab_cli.common import state\n"
        "ep = sys.argv[1]\n"
        "by_ep = {a.endpoint for a in state.client.list_assignments()}\n"
        "if ep in by_ep:\n"
        "    state.client.unassign(ep)\n"
        "    print('unassigned', ep)\n"
    )
    for launcher in (["py", "-3.13", "-c", code, endpoint], [sys.executable, "-c", code, endpoint]):
        try:
            res = subprocess.run(  # noqa: S603
                launcher, capture_output=True, text=True, timeout=60, check=False
            )
            if res.returncode == 0:
                if res.stdout.strip():
                    print(res.stdout.strip(), file=sys.stderr)
                return
        except (FileNotFoundError, subprocess.TimeoutExpired):
            continue


def stop_all_assignments() -> int:
    """Stop all tracked sessions and unassign every server-side assignment (including [?] orphans)."""
    cfg_dir = Path.home() / ".config" / "colab-cli"
    if cfg_dir.is_dir():
        for sf in sorted(cfg_dir.glob("*.json")):
            if sf.name in {"settings.json"}:
                continue
            try:
                data = json.loads(sf.read_text(encoding="utf-8"))
            except Exception:
                continue
            if isinstance(data, dict):
                for name in list(data.keys()):
                    _run_capture(_colab_argv(sf, "stop", "-s", str(name)), timeout=120, check=False)

    code = (
        "from colab_cli.common import state\n"
        "items = state.client.list_assignments()\n"
        "for a in items:\n"
        "    state.client.unassign(a.endpoint)\n"
        "    print('unassigned', a.endpoint, a.accelerator.value, a.variant.name)\n"
        "left = state.client.list_assignments()\n"
        "print('remaining_assignments', len(left))\n"
    )
    for launcher in (["py", "-3.13", "-c", code], [sys.executable, "-c", code]):
        try:
            res = subprocess.run(launcher, capture_output=True, text=True, timeout=120, check=False)  # noqa: S603
            if res.returncode == 0:
                if res.stdout.strip():
                    print(res.stdout.strip())
                break
        except FileNotFoundError:
            continue
    print(usage_text())
    return 0


def build_repo_tarball() -> Path:
    """Create a clean temporary .tar.gz of repo code/configs with LF shell scripts."""
    fd, tmp_name = tempfile.mkstemp(prefix="lungscope_repo_", suffix=".tar.gz")
    os.close(fd)
    tar_path = Path(tmp_name)

    with tarfile.open(tar_path, "w:gz") as tf:
        for root, dirs, files in os.walk(REPO_ROOT):
            rel_root = Path(root).relative_to(REPO_ROOT)
            if rel_root == Path("."):
                dirs[:] = [d for d in dirs if d not in SKIP_TOP_DIRS]
            else:
                dirs[:] = [d for d in dirs if d not in {"__pycache__", ".pytest_cache"}]

            for fname in sorted(files):
                if fname in SKIP_NAMES or fname.startswith(".env."):
                    continue
                fpath = Path(root) / fname
                rel_posix = fpath.relative_to(REPO_ROOT).as_posix()
                # Allow tracked LFS model_weights/*.pt when present, skip generated binaries elsewhere
                if not rel_posix.startswith("model_weights/"):
                    if fpath.suffix.lower() in SKIP_SUFFIXES:
                        continue
                raw = fpath.read_bytes()
                if fpath.suffix.lower() in {".sh", ".bash", ".py", ".yaml", ".yml", ".toml", ".cfg"}:
                    raw = raw.replace(b"\r\n", b"\n")
                info = tarfile.TarInfo(name=rel_posix)
                info.size = len(raw)
                info.mtime = int(fpath.stat().st_mtime)
                info.mode = 0o755 if fpath.suffix.lower() in {".sh", ".bash"} else 0o644
                tf.addfile(info, io.BytesIO(raw))
    return tar_path


def _read_endpoint(state_file: Path, session_name: str) -> str:
    if not state_file.is_file():
        return ""
    try:
        data = json.loads(state_file.read_text(encoding="utf-8"))
        return str((data.get(session_name) or {}).get("endpoint") or "")
    except Exception:
        return ""


def create_session(session_name: str, gpu: str | None, high_mem: bool) -> tuple[Path, str]:
    state_file = _state_file(session_name)
    args = ["new", "-s", session_name]
    if gpu:
        args.extend(["--gpu", gpu])
    if high_mem:
        args.append("--high-mem")
    if state_file.exists():
        raise ColabGuardError(f"session state already exists for {session_name}")
    try:
        _, out, err = _run_capture(_colab_argv(state_file, *args), timeout=180, check=True)
    except BaseException:
        endpoint = _read_endpoint(state_file, session_name)
        if endpoint:
            stop_session(session_name, state_file, endpoint)
        else:
            print(f"[colab_guard] allocation outcome uncertain for {session_name}", file=sys.stderr)
            print(sessions_text(), file=sys.stderr)
            print(usage_text(), file=sys.stderr)
        raise
    endpoint = _read_endpoint(state_file, session_name)
    hw = f"GPU:{gpu.upper()}" if gpu else ("CPU-HighMem" if high_mem else "CPU")
    print(f"[colab_guard] allocated session={session_name} endpoint={endpoint} hw={hw}", file=sys.stderr)
    if (out or err).strip():
        for line in (out + "\n" + err).splitlines():
            if line.strip():
                print(f"  {line.strip()}", file=sys.stderr)
    return state_file, endpoint


def stop_session(session_name: str, state_file: Path, endpoint: str = "") -> None:
    ep = endpoint or _read_endpoint(state_file, session_name)
    _run_capture(_colab_argv(state_file, "stop", "-s", session_name), timeout=180, check=False)
    if ep:
        unassign_endpoint(ep)
    assignments = sessions_text()
    print(assignments, file=sys.stderr)
    if not assignments or (ep and ep in assignments):
        raise ColabGuardError(f"could not verify release of session {session_name}")
    if not ep and "No active sessions found on server" not in assignments:
        raise ColabGuardError(f"could not identify the assignment for {session_name}")
    try:
        state_file.unlink(missing_ok=True)
    except OSError:
        pass
    print(f"[colab_guard] stopped session={session_name} endpoint={ep}", file=sys.stderr)


@contextmanager
def keep_workstation_awake():
    """Keep Windows idle sleep from stopping the local supervisor during owned billing."""
    if os.name != "nt":
        yield
        return
    import ctypes

    execution_state = ctypes.windll.kernel32.SetThreadExecutionState
    execution_state.argtypes = [ctypes.c_uint]
    execution_state.restype = ctypes.c_uint
    continuous = 0x80000000
    system_required = 0x00000001
    if not execution_state(continuous | system_required):
        raise ColabGuardError("could not acquire a Windows stay-awake request for the supervisor")
    try:
        yield
    finally:
        execution_state(continuous)


def _exec_python_file(state_file: Path, session_name: str, py_file: Path, timeout_sec: int = 120) -> int:
    """Execute a short control command with both CLI and subprocess deadlines."""
    argv = _colab_argv(
        state_file,
        "exec",
        "-s",
        session_name,
        "--timeout",
        str(timeout_sec),
        "-f",
        str(py_file),
    )
    rc, out, err = _run_capture(argv, timeout=timeout_sec + 10, check=False)
    marker_code: int | None = None
    for line in (out + err).splitlines(keepends=True):
        if line.startswith("__COLAB_GUARD_EXIT__="):
            try:
                marker_code = int(line.strip().split("=", 1)[1])
            except ValueError:
                marker_code = 1
        else:
            sys.stdout.write(line)
            sys.stdout.flush()
    if marker_code is not None:
        return marker_code
    return rc


def sync_and_prepare(
    state_file: Path,
    session_name: str,
    *,
    sync_repo: bool = True,
    upload_rclone: bool = True,
) -> None:
    tar_path: Path | None = None
    try:
        if sync_repo:
            tar_path = build_repo_tarball()
            _run_capture(
                _colab_argv(
                    state_file,
                    "upload",
                    "-s",
                    session_name,
                    str(tar_path),
                    "/content/_lungscope_repo.tar.gz",
                ),
                timeout=600,
                check=True,
            )
        if upload_rclone:
            conf = Path(os.environ.get("APPDATA", "")) / "rclone" / "rclone.conf"
            if conf.is_file():
                _run_capture(
                    _colab_argv(
                        state_file,
                        "upload",
                        "-s",
                        session_name,
                        str(conf),
                        "/content/_rclone_tmp.conf",
                    ),
                    timeout=180,
                    check=True,
                )

        setup_code = """
import os, shutil, tarfile
from pathlib import Path

repo_tar = Path("/content/_lungscope_repo.tar.gz")
if repo_tar.is_file():
    target = Path("/content/lungscope")
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(repo_tar, "r:gz") as tf:
        try:
            tf.extractall(target, filter="data")
        except TypeError:
            tf.extractall(target)
    repo_tar.unlink(missing_ok=True)

rclone_tmp = Path("/content/_rclone_tmp.conf")
if rclone_tmp.is_file():
    dst_dir = Path("/root/.config/rclone")
    dst_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(dst_dir, 0o700)
    dst = dst_dir / "rclone.conf"
    shutil.move(str(rclone_tmp), str(dst))
    os.chmod(dst, 0o600)

print("__COLAB_GUARD_EXIT__=0")
"""
        fd, setup_py = tempfile.mkstemp(prefix="colab_setup_", suffix=".py")
        os.close(fd)
        setup_path = Path(setup_py)
        try:
            setup_path.write_text(setup_code, encoding="utf-8")
            rc = _exec_python_file(state_file, session_name, setup_path, timeout_sec=90)
            if rc != 0:
                raise ColabGuardError(f"remote setup failed with code {rc}")
        finally:
            setup_path.unlink(missing_ok=True)
    finally:
        if tar_path is not None:
            tar_path.unlink(missing_ok=True)


class RecoveryPolicyError(ColabGuardError):
    """The requested VM policy would bill without a bound, or would retry a code failure."""


MAX_GRACE_SECONDS = 900.0
MAX_TRANSIENT_RETRIES = 2


def classify_remote_failure(text: str) -> str:
    """``fatal`` code and data errors, ``transient`` infrastructure, otherwise ``unknown``.

    Unknown is not retried. A line that contains both a programming error and a 403 is
    fatal, so a tensor or checkpoint bug cannot hide inside a rate-limit message.
    """
    lowered = text.lower()
    fatal_markers = (
        "modulenotfounderror",
        "detectorshapeerror",
        "non-finite",
        "nan",
        "missing key",
        "unexpected key",
        "size mismatch",
        "checkpoint incompatible",
        "checkpoint rejected",
        "invalid annotation",
        "keyerror",
        "valueerror",
        "assertionerror",
        "typeerror",
        "runtimeerror",
    )
    if any(marker in lowered for marker in fatal_markers):
        return "fatal"
    transient_markers = (
        "ratelimitexceeded",
        "rate_limit_exceeded",
        "couldn't find the root directory",
        "connection was lost",
        "timeoutexpired",
        "read timed out",
        "temporarily unavailable",
        "503 service",
        "429",
        "403",
    )
    if any(marker in lowered for marker in transient_markers):
        return "transient"
    return "unknown"


def decide_after_failure(kind: str, attempt: int, retry_transient: int) -> str:
    """Retry only a transient infrastructure failure, and only within the configured count."""
    if kind == "transient" and attempt < retry_transient:
        return "retry"
    return "stop"


def validate_recovery_policy(
    *,
    keep: bool,
    grace_seconds: float,
    max_runtime_seconds: float,
    max_units: float,
    retry_transient: int,
) -> None:
    """Refuse an unbounded VM and refuse a retry count that could loop."""
    if keep:
        raise RecoveryPolicyError(
            "--keep would leave the VM billing after the training process exits. "
            f"Use --grace-seconds, at most {int(MAX_GRACE_SECONDS)}, then the VM stops."
        )
    if not math.isfinite(grace_seconds) or not 0 <= grace_seconds <= MAX_GRACE_SECONDS:
        raise RecoveryPolicyError(
            f"--grace-seconds must be between 0 and {int(MAX_GRACE_SECONDS)}; got {grace_seconds}"
        )
    if not math.isfinite(max_runtime_seconds) or max_runtime_seconds < 0:
        raise RecoveryPolicyError(f"--max-runtime-seconds must be >= 0; got {max_runtime_seconds}")
    if not math.isfinite(max_units) or max_units < 0:
        raise RecoveryPolicyError(f"--max-units must be >= 0; got {max_units}")
    if retry_transient < 0 or retry_transient > MAX_TRANSIENT_RETRIES:
        raise RecoveryPolicyError(
            f"--retry-transient must be between 0 and {MAX_TRANSIENT_RETRIES}; got {retry_transient}"
        )


def parse_balance(text: str) -> float | None:
    """The last number on a line that mentions the balance. ``None`` when it is absent."""
    import re

    for line in text.splitlines():
        if "balance" not in line.lower():
            continue
        numbers = re.findall(r"\d+\.\d+|\d+", line)
        if numbers:
            return float(numbers[-1])
    return None


def spend_exceeded(start: float | None, now: float | None, max_units: float) -> bool:
    """Check the spend limit at the billing meter's displayed precision."""
    if max_units <= 0 or start is None or now is None:
        return False
    return round(start - now, 2) >= max_units


def runtime_exceeded(elapsed: float, max_runtime_seconds: float) -> bool:
    """True once the training process has run longer than its own limit."""
    return max_runtime_seconds > 0 and elapsed >= max_runtime_seconds


def persist_failure_log(text: str, dest: Path) -> Path:
    """Write the polled training log on the machine that owns the guard, not the VM disk."""
    target = Path(dest)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    return target


def guard_log_remote(model: str, run_name: str) -> str:
    """Drive path for a guard log. The VM disk is deleted when the session stops."""
    return f"gdrive:lungscope/runs/{model}/{run_name}/guard.log"


def training_kill_source(pid_file: str) -> str:
    """Python that signals the training process group and does not stop the VM."""
    return (
        "import os, signal\n"
        "from pathlib import Path\n"
        f"pid_path = Path({pid_file!r})\n"
        "if not pid_path.is_file():\n"
        "    print('no training pid', flush=True)\n"
        "    raise SystemExit(0)\n"
        "pid = int(pid_path.read_text(encoding='utf-8').strip())\n"
        "os.killpg(pid, signal.SIGTERM)\n"
        "print(f'training pid {pid} SIGTERM', flush=True)\n"
    )


def _signal_remote_training(state_file: Path, session_name: str, pid_file: str) -> None:
    """Stop the training process. The caller stops the VM later, on its own."""
    fd, name = tempfile.mkstemp(prefix="colab_kill_", suffix=".py")
    os.close(fd)
    path = Path(name)
    try:
        path.write_text(training_kill_source(pid_file), encoding="utf-8")
        _exec_python_file(state_file, session_name, path, timeout_sec=60)
    finally:
        path.unlink(missing_ok=True)


def _copy_log_remote(remote: str, text: str, local: Path | None = None) -> None:
    """Best-effort copy of the already-polled log. A failed copy is not a training retry."""
    temporary = None
    path = local if local is not None and local.is_file() else None
    if path is None:
        fd, temporary = tempfile.mkstemp(prefix="guard_log_", suffix=".log")
        os.close(fd)
        path = Path(temporary)
        path.write_text(text, encoding="utf-8")
    try:
        rc, _, _ = _run_capture(
            ["rclone", "copyto", str(path), remote, "--retries", "1", "--tpslimit", "2"],
            timeout=30,
            check=False,
        )
        if rc != 0:
            print(f"[colab_guard] log copy failed with code {rc}", file=sys.stderr)
    finally:
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)


def remote_release_source(completion_file: str, timeout_seconds: float, grace_seconds: float = 90.0) -> str:
    """Arm a VM-local release process using the managed runtime's own release API."""
    worker = f"""
import time
from pathlib import Path
from google.colab import runtime

deadline = time.monotonic() + {timeout_seconds!r}
completion = Path({completion_file!r})
while (left := deadline - time.monotonic()) > 0:
    if completion.is_file():
        time.sleep(min(left, {grace_seconds!r}))
        break
    time.sleep(min(left, 2))
runtime.unassign()
"""
    return f"""
import os, subprocess, sys
from google.colab import runtime

if not os.environ.get("TBE_RUNTIME_ADDR") or not callable(runtime.unassign):
    raise RuntimeError("Colab runtime-side release is unavailable")
with open({(completion_file + '.release.log')!r}, "ab") as log:
    subprocess.Popen([sys.executable, "-c", {worker!r}], stdin=subprocess.DEVNULL,
                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
print("__COLAB_GUARD_EXIT__=0", flush=True)
"""


def arm_remote_release(state_file: Path, session_name: str, job_id: str, timeout_seconds: float) -> None:
    source = remote_release_source(f"/tmp/_ls_job_{job_id}.rc", timeout_seconds)
    fd, name = tempfile.mkstemp(prefix="colab_release_", suffix=".py")
    os.close(fd)
    path = Path(name)
    try:
        path.write_text(source, encoding="utf-8")
        if _exec_python_file(state_file, session_name, path, timeout_sec=60) != 0:
            raise ColabGuardError("could not arm runtime-side release")
    finally:
        path.unlink(missing_ok=True)


def run_remote_shell(
    state_file: Path,
    session_name: str,
    shell_command: str,
    poll_sec: float = 15.0,
    *,
    max_runtime_seconds: float = 0.0,
    max_units: float = 0.0,
    start_balance: float | None = None,
    log_sink: list | None = None,
    job_id: str | None = None,
) -> int:
    """Launch `shell_command` detached in the VM and poll logs in short ticks.

    The training process is the child started here. Returning from this function does
    not stop the VM; ``_with_stop`` does that. ``max_runtime_seconds`` and ``max_units``
    kill that child only. A zero limit leaves the child until it exits.

    A single long `colab exec` WebSocket drops after ~55 minutes because Colab's
    runtime proxy token (`tokenExpiresInSeconds=3600`) is only refreshed when a
    new CLI invocation calls `state.get_session()`. Launching detached and polling
    every `poll_sec` seconds keeps the proxy token fresh across multi-hour runs
    and survives transient network blips without killing the in-VM job.
    """
    job_id = job_id or uuid.uuid4().hex[:8]
    log_file = f"/tmp/_ls_job_{job_id}.log"
    rc_file = f"/tmp/_ls_job_{job_id}.rc"
    pid_file = f"/tmp/_ls_job_{job_id}.pid"

    def check_limits(started: float, *, check_spend: bool) -> tuple[int, str]:
        if runtime_exceeded(time.monotonic() - started, max_runtime_seconds):
            return 124, "runtime limit reached"
        if check_spend and max_units > 0:
            try:
                balance = parse_balance(usage_text())
            except ColabGuardError:
                balance = None
            if start_balance is None or balance is None:
                return 76, "compute balance unavailable"
            if spend_exceeded(start_balance, balance, max_units):
                return 76, "spend limit reached"
        return 0, ""

    started = time.monotonic()
    rc, reason = check_limits(started, check_spend=True)
    if rc:
        print(f"[colab_guard] {reason} before remote launch", file=sys.stderr)
        return rc
    supervisor = f"""
import os, signal, subprocess
from pathlib import Path

proc = subprocess.Popen(
    ["bash", "-c", {shell_command!r}],
    cwd="/content/lungscope",
    start_new_session=True,
)
Path({pid_file!r}).write_text(str(proc.pid), encoding="utf-8")
try:
    rc = proc.wait(timeout={max_runtime_seconds or None!r})
except subprocess.TimeoutExpired:
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            break
        if sig == signal.SIGTERM:
            import time
            time.sleep(15)
    proc.wait()
    rc = 124
Path({pid_file!r}).unlink(missing_ok=True)
target = Path({rc_file!r})
temp = target.with_suffix(".tmp")
temp.write_text(str(rc), encoding="utf-8")
temp.replace(target)
"""
    launch_code = f"""
import subprocess, sys

with open({log_file!r}, "wb") as out:
    subprocess.Popen(
        [sys.executable, "-c", {supervisor!r}],
        stdin=subprocess.DEVNULL,
        stdout=out,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
print("__COLAB_GUARD_EXIT__=0", flush=True)
"""
    fd, launch_py = tempfile.mkstemp(prefix="colab_launch_", suffix=".py")
    os.close(fd)
    launch_path = Path(launch_py)
    try:
        launch_path.write_text(launch_code, encoding="utf-8")
        rc = _exec_python_file(state_file, session_name, launch_path, timeout_sec=120)
        if rc != 0:
            raise ColabGuardError(f"failed to launch detached command (code {rc})")
    finally:
        launch_path.unlink(missing_ok=True)

    offset = 0
    consecutive_errors = 0
    last_spend = started
    fd_p, poll_py = tempfile.mkstemp(prefix="colab_poll_", suffix=".py")
    os.close(fd_p)
    poll_path = Path(poll_py)
    try:
        while True:
            check_spend = time.monotonic() - last_spend >= 60
            if check_spend:
                last_spend = time.monotonic()
            limit_rc, reason = check_limits(started, check_spend=check_spend)
            if limit_rc:
                message = f"[colab_guard] {reason}; stopping remote command"
                print(message, file=sys.stderr)
                if log_sink is not None:
                    log_sink.append(f"\n{message}\n")
                try:
                    _signal_remote_training(state_file, session_name, pid_file)
                except Exception as exc:
                    print(f"[colab_guard] training signal failed: {exc}", file=sys.stderr)
                return limit_rc
            poll_code = f"""
import base64, json
from pathlib import Path

log_p = Path({log_file!r})
rc_p = Path({rc_file!r})
off = {offset}
chunk = b""
if log_p.is_file():
    with log_p.open("rb") as fh:
        fh.seek(off)
        chunk = fh.read(512 * 1024)
        new_off = fh.tell()
else:
    new_off = off

done_rc = None
if rc_p.is_file() and len(chunk) == 0:
    try:
        done_rc = int(rc_p.read_text(encoding="utf-8").strip())
    except ValueError:
        done_rc = 1

payload = {{
    "offset": new_off,
    "b64": base64.b64encode(chunk).decode("ascii"),
    "rc": done_rc,
}}
print("__POLL_JSON__=" + json.dumps(payload), flush=True)
"""
            poll_path.write_text(poll_code, encoding="utf-8")
            argv = _colab_argv(
                state_file, "exec", "-s", session_name, "--timeout", "20", "-f", str(poll_path)
            )
            remaining = max_runtime_seconds - (time.monotonic() - started)
            poll_timeout = min(25.0, max(0.1, remaining)) if max_runtime_seconds else 25
            code, out, err = _run_capture(argv, timeout=poll_timeout, check=False)
            parsed = None
            for line in (out or "").splitlines():
                if line.startswith("__POLL_JSON__="):
                    try:
                        parsed = json.loads(line.split("=", 1)[1])
                    except json.JSONDecodeError:
                        parsed = None
            if parsed is None:
                consecutive_errors += 1
                detail = (err or out or "").strip()[-300:]
                print(
                    f"[colab_guard] poll warning ({consecutive_errors}/30): code={code} {detail}",
                    file=sys.stderr,
                )
                if consecutive_errors >= 30:
                    raise ColabGuardError(f"lost contact with session {session_name} after 30 retries")
                time.sleep(min(5.0, poll_sec, max(0.0, remaining)) if max_runtime_seconds else min(5.0, poll_sec))
                continue

            consecutive_errors = 0
            raw_bytes = b""
            if parsed.get("b64"):
                import base64 as _b64

                raw_bytes = _b64.b64decode(parsed["b64"])
            if raw_bytes:
                decoded = raw_bytes.decode("utf-8", errors="replace")
                sys.stdout.write(decoded)
                sys.stdout.flush()
                if log_sink is not None:
                    log_sink.append(decoded)
            offset = int(parsed["offset"])

            if parsed["rc"] is not None:
                return int(parsed["rc"])

            # If chunk hit 512 KB cap, drain immediately without sleeping
            if len(raw_bytes) < 512 * 1024:
                time.sleep(min(poll_sec, max(0.0, remaining)) if max_runtime_seconds else poll_sec)
    finally:
        poll_path.unlink(missing_ok=True)


def _with_stop(
    session_name: str,
    gpu: str | None,
    high_mem: bool,
    keep: bool,
    body,
    *,
    require_balance: bool = False,
) -> int:
    start_usage = usage_text()
    start_balance = parse_balance(start_usage)
    if require_balance and start_balance is None:
        raise ColabGuardError("compute balance unavailable before allocation")
    print(f"[colab_guard] start usage:\n{start_usage}", file=sys.stderr)
    t0 = time.monotonic()
    state_file, endpoint = create_session(session_name, gpu=gpu, high_mem=high_mem)
    try:
        return body(state_file, session_name, start_balance)
    finally:
        elapsed = time.monotonic() - t0
        if keep:
            print(
                f"[colab_guard] --keep set; session={session_name} endpoint={endpoint} left running "
                f"after {elapsed:.1f}s",
                file=sys.stderr,
            )
        else:
            try:
                stop_session(session_name, state_file, endpoint=endpoint)
            finally:
                end_usage = usage_text()
                print(f"[colab_guard] elapsed={elapsed:.1f}s end usage:\n{end_usage}", file=sys.stderr)
                if require_balance and parse_balance(end_usage) is None:
                    raise ColabGuardError("ending compute balance unavailable")


def _default_name(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:6]}"


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("status", help="print active Colab sessions and compute unit usage")
    sub.add_parser("stop-all", help="stop all tracked sessions and unassign all server-side runtimes")

    p_exec = sub.add_parser("exec", help="allocate -> sync -> run shell command -> always stop")
    p_exec.add_argument("shell_command", help="bash -lc command run inside /content/lungscope")
    p_exec.add_argument("--gpu", default=None, help="optional GPU type (e.g. L4, T4, A100)")
    p_exec.add_argument("--high-mem", action="store_true", help="request High-RAM shape")
    p_exec.add_argument("--session", default=None, help="explicit session name")
    p_exec.add_argument("--no-sync", action="store_true", help="skip repo tarball upload")
    p_exec.add_argument("--no-rclone", action="store_true", help="skip rclone.conf upload")
    p_exec.add_argument("--keep", action="store_true", help="refused; it would leave the VM billing")
    p_exec.add_argument(
        "--grace-seconds",
        type=float,
        default=0.0,
        help="pause after the training process exits, then stop the VM (max 900)",
    )
    p_exec.add_argument(
        "--max-runtime-seconds",
        type=float,
        default=0.0,
        help="kill the training process after this many seconds; 0 means no extra cap",
    )
    p_exec.add_argument(
        "--max-units",
        type=float,
        default=0.0,
        help="kill the training process after the balance falls by more than this; 0 means no cap",
    )
    p_exec.add_argument(
        "--retry-transient",
        type=int,
        default=0,
        help="retries for a 403 or a dropped connection only; code errors are never retried",
    )
    p_exec.add_argument("--log-local", default=None, help="write the polled training log here before the VM stops")
    p_exec.add_argument("--log-remote", default=None, help="copy that log to this rclone destination")
    p_exec.add_argument("--remote-release", action="store_true",
                        help="arm a runtime-side release deadline before syncing code")

    p_gate = sub.add_parser("gate", help="allocate -> sync -> run colab_gate.sh NN -> always stop")
    p_gate.add_argument("step", help="step number, e.g. 06")
    p_gate.add_argument("--gpu", default=None, help="optional GPU type (default: CPU)")
    p_gate.add_argument("--high-mem", action="store_true", help="request High-RAM shape")
    p_gate.add_argument("--setup", default="", help="shell command run before colab_gate.sh")

    p_job = sub.add_parser("job", help="allocate -> sync -> run colab_job.sh <module> -> always stop")
    p_job.add_argument("module", help="python module, e.g. lungscope.train.segmenter")
    p_job.add_argument("--gpu", default=None, help="optional GPU type")
    p_job.add_argument("--high-mem", action="store_true", help="request High-RAM shape")
    p_job.add_argument("--setup", default="", help="shell command run before colab_job.sh")
    p_job.add_argument("--pull", action="append", default=[], help="remote:local file pair to download before stop")
    p_job.add_argument("args", nargs=argparse.REMAINDER, help="arguments after --")

    args = parser.parse_args(argv)

    try:
        if args.command == "status":
            print(sessions_text())
            print("---")
            print(usage_text())
            return 0

        if args.command == "stop-all":
            return stop_all_assignments()

        if args.command == "exec":
            validate_recovery_policy(
                keep=args.keep,
                grace_seconds=args.grace_seconds,
                max_runtime_seconds=args.max_runtime_seconds,
                max_units=args.max_units,
                retry_transient=args.retry_transient,
            )
            if args.remote_release and (not args.max_runtime_seconds or args.retry_transient or args.grace_seconds):
                raise RecoveryPolicyError("runtime-side release needs a deadline and a single attempt without grace")
            name = args.session or _default_name("ls-exec")

            def body(sf: Path, sname: str, start_balance: float | None) -> int:
                job_id = None
                if args.remote_release:
                    job_id = uuid.uuid4().hex[:8]
                    arm_remote_release(sf, sname, job_id, args.max_runtime_seconds)
                sync_and_prepare(
                    sf,
                    sname,
                    sync_repo=not args.no_sync,
                    upload_rclone=not args.no_rclone,
                )
                attempt = 0
                while True:
                    sink: list[str] = []
                    rc = run_remote_shell(
                        sf,
                        sname,
                        args.shell_command,
                        max_runtime_seconds=args.max_runtime_seconds,
                        max_units=args.max_units,
                        start_balance=start_balance,
                        log_sink=sink,
                        job_id=job_id,
                    )
                    text = "".join(sink)
                    local_log = Path(args.log_local) if args.log_local else None
                    if local_log is not None:
                        persist_failure_log(text, local_log)
                    if args.log_remote and text:
                        _copy_log_remote(args.log_remote, text, local_log)
                    if rc == 0:
                        return 0
                    if rc == 124:
                        kind = "runtime"
                    elif rc == 76:
                        kind = "spend"
                    else:
                        kind = classify_remote_failure(text)
                    print(f"[colab_guard] training exit {rc} class={kind}", file=sys.stderr)
                    if decide_after_failure(kind, attempt, args.retry_transient) == "retry":
                        attempt += 1
                        print(
                            f"[colab_guard] retry {attempt} after a transient infrastructure failure",
                            file=sys.stderr,
                        )
                        continue
                    if args.grace_seconds:
                        print(
                            f"[colab_guard] training process has exited; VM stops after {args.grace_seconds:.0f}s",
                            file=sys.stderr,
                        )
                        time.sleep(args.grace_seconds)
                    return rc

            with keep_workstation_awake():
                return _with_stop(name, args.gpu, args.high_mem, False, body, require_balance=args.max_units > 0)

        if args.command == "gate":
            name = _default_name(f"ls-gate{int(args.step):02d}")

            def body(sf: Path, sname: str, _start_balance: float | None) -> int:
                sync_and_prepare(sf, sname)
                cmd = f"bash scripts/colab_gate.sh {shlex.quote(str(args.step))}"
                if args.setup:
                    cmd = f"{args.setup} && {cmd}"
                return run_remote_shell(sf, sname, cmd)

            return _with_stop(name, args.gpu, args.high_mem, False, body)

        if args.command == "job":
            name = _default_name("ls-job")
            extra = [a for a in args.args if a != "--"]

            def body(sf: Path, sname: str, _start_balance: float | None) -> int:
                sync_and_prepare(sf, sname)
                extra_q = " ".join(shlex.quote(a) for a in extra)
                cmd = f"bash scripts/colab_job.sh {shlex.quote(args.module)} {extra_q}".strip()
                if args.setup:
                    cmd = f"{args.setup} && {cmd}"
                rc = run_remote_shell(sf, sname, cmd)
                for pair in args.pull:
                    remote_p, _, local_p = pair.partition(":")
                    if remote_p and local_p:
                        Path(local_p).parent.mkdir(parents=True, exist_ok=True)
                        _run_capture(
                            _colab_argv(sf, "download", "-s", sname, remote_p, local_p),
                            timeout=1800,
                            check=False,
                        )
                return rc

            return _with_stop(name, args.gpu, args.high_mem, False, body)

    except ColabGuardError as exc:
        print(f"[colab_guard] error: {exc}", file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
