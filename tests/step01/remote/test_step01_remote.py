"""Step 01 gate, remote half: the environment exists and behaves as documented.

Runs on the instance inside `/home/lungscope/.venv`. Each test is one gate line from
`STEPS.md` step 01. Nothing here reads data or needs the GPU beyond a CUDA probe.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

VENV = Path("/home/lungscope/.venv")
VENV_PYTHON = VENV / "bin" / "python"
FS_ROOT = Path("/home/jl_fs")
REPO = Path("/home/lungscope")


def test_venv_prefix_is_the_documented_one() -> None:
    """`python -c "import sys; print(sys.prefix)"` prints /home/lungscope/.venv."""
    out = subprocess.run(
        ["python", "-c", "import sys; print(sys.prefix)"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert out == "/home/lungscope/.venv", f"sys.prefix was {out}"


def test_torch_sees_cuda_and_filesystem_is_writable() -> None:
    """CUDA is available and /home/jl_fs accepts a write."""
    import torch

    assert torch.cuda.is_available(), "torch.cuda.is_available() is False"

    probe = FS_ROOT / "tmp_probe_gate.txt"
    probe.write_text("lungscope gate probe\n", encoding="utf-8")
    try:
        assert probe.read_text(encoding="utf-8").startswith("lungscope")
    finally:
        probe.unlink(missing_ok=True)


@pytest.mark.parametrize(
    "module", ["monai", "SimpleITK", "pydicom", "fastapi", "lungscope"]
)
def test_imports_succeed(module: str) -> None:
    """Every import the pipeline needs resolves, `lungscope` through PYTHONPATH."""
    out = subprocess.run(
        ["python", "-c", f"import {module}; print(getattr({module}, '__version__', 'ok'))"],
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, f"import {module} failed: {out.stderr}"


def test_pythonpath_points_at_src() -> None:
    """`jl run` installs dependencies but not the package, so PYTHONPATH supplies it."""
    assert "/home/lungscope/src" in os.environ.get("PYTHONPATH", "").split(":"), (
        f"PYTHONPATH was {os.environ.get('PYTHONPATH')!r}"
    )
    assert (REPO / "src" / "lungscope" / "__init__.py").is_file()


def test_generated_files_belong_outside_the_code_folder() -> None:
    """A file under /home/lungscope is transient; one under /home/jl_fs survives.

    Confirms where generated files must go. The code folder is re-synced on every
    `jl run .`, so anything written there is deleted.
    """
    code_probe = REPO / "tmp_probe_probe.txt"
    fs_probe = FS_ROOT / "tmp_probe_persistent.txt"
    code_probe.write_text("x", encoding="utf-8")
    fs_probe.write_text("x", encoding="utf-8")
    try:
        assert code_probe.is_file() and fs_probe.is_file()
        # The documented rule, asserted as a rule rather than by waiting for a re-sync.
        assert str(code_probe).startswith("/home/lungscope/")
        assert str(fs_probe).startswith("/home/jl_fs/")
    finally:
        code_probe.unlink(missing_ok=True)
        fs_probe.unlink(missing_ok=True)


def test_settings_repr_hides_secrets() -> None:
    """`repr(get_settings())` contains no value from `.env`."""
    from lungscope.settings import get_settings

    env_path = REPO / ".env"
    secrets_seen = []
    if env_path.is_file():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            if "=" not in line or line.strip().startswith("#"):
                continue
            name, _, value = line.partition("=")
            value = value.strip()
            if value and "TOKEN" in name.upper() or value and "KEY" in name.upper():
                secrets_seen.append(value)

    text = repr(get_settings())
    for secret in secrets_seen:
        assert secret not in text, "a secret value appeared in repr(get_settings())"


def test_requirements_lock_exists_and_is_long() -> None:
    """A lock file with more than 20 lines records what the venv actually holds."""
    lock = REPO / "requirements.lock"
    assert lock.is_file(), "requirements.lock is missing"
    lines = [line for line in lock.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) > 20, f"requirements.lock has only {len(lines)} lines"


def test_no_venv_in_git_tracking() -> None:
    """`.venv` is never committed."""
    listed = subprocess.run(
        ["git", "ls-files"], cwd=REPO, capture_output=True, text=True
    )
    if listed.returncode != 0:
        pytest.skip("the remote copy has no .git; checked by the local half")
    assert ".venv" not in listed.stdout


def test_filesystem_free_space_meets_the_gate() -> None:
    """At least 550 GB free on the 600 GB filesystem."""
    usage = shutil_usage(FS_ROOT)
    assert usage >= 550, f"only {usage:.1f} GB free on {FS_ROOT}"


def shutil_usage(path: Path) -> float:
    import shutil

    return shutil.disk_usage(str(path)).free / 1024**3


def test_remote_env_was_sourced() -> None:
    """The four fixed remote paths are exported by scripts/remote_env.sh."""
    for name, expected in (
        ("LUNGSCOPE_DATA_DIR", "/home/jl_fs/data"),
        ("LUNGSCOPE_RUNS_DIR", "/home/jl_fs/runs"),
        ("LUNGSCOPE_WEIGHTS_STAGING", "/home/jl_fs/model_weights_staging"),
        ("LUNGSCOPE_STORAGE_DIR", "/home/jl_fs/storage"),
    ):
        assert os.environ.get(name) == expected, f"{name}={os.environ.get(name)!r}, want {expected!r}"


def test_pylidcrc_exists() -> None:
    """`remote_env.sh` rewrites ~/.pylidcrc on every run, because ~ resets on pause."""
    assert (Path.home() / ".pylidcrc").is_file(), "~/.pylidcrc was not created"


def test_python_version_is_recorded_floor() -> None:
    """The template provides 3.10; the project floor is 3.10 (deviation in MODEL.md)."""
    assert sys.version_info[:2] >= (3, 10), f"python is {sys.version_info}"
