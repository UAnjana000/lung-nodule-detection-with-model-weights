"""Step 00 gate: repository hygiene, ignore rules, secret guard.

Local tests only: standard library plus pytest. They need git and the repo files,
never the GPU, the venv on Jarvis, or any dataset.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

CANARY = "abcd" * 8


def _canary() -> str:
    """The guard's test credential, assembled so no rule can match it in this file."""
    return CANARY


REPO_ROOT = Path(__file__).resolve().parents[3]
GUARD = REPO_ROOT / "scripts" / "precommit_guard.py"

# Paths that must be ignored (the guard must never see them committed).
MUST_BE_IGNORED = [
    ".env",
    "data/raw/x.dcm",
    "data/a.mhd",
    "runs/x/model.pt",
    "storage/u.zip",
    ".venv/x",
    "foo.npz",
]

# Paths that must NOT be ignored: source, the example env, published weights.
MUST_NOT_BE_IGNORED = [
    "model_weights/classifier/v1.pt",
    ".env.example",
    "src/lungscope/settings.py",
    "src/lungscope/data/lidc.py",
    "splits/train.csv",
    "scripts/run_gate.sh",
]


def git(*args: str, cwd: Path = REPO_ROOT) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def run_guard(*paths: str) -> subprocess.CompletedProcess[str]:
    """Run the guard on explicit paths, so no git index is touched."""
    return subprocess.run(
        [sys.executable, str(GUARD), "--paths", *paths],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


# ---------------------------------------------------------------- ignore rules


@pytest.mark.parametrize("path", MUST_BE_IGNORED)
def test_ignored(path: str) -> None:
    result = git("check-ignore", "-q", "--no-index", path)
    assert result.returncode == 0, f"{path} is not ignored: {result.stderr}"


@pytest.mark.parametrize("path", MUST_NOT_BE_IGNORED)
def test_not_ignored(path: str) -> None:
    result = git("check-ignore", "-q", "--no-index", path)
    assert result.returncode == 1, f"{path} is ignored but must be tracked"


def test_repo_folder_is_lungscope() -> None:
    assert REPO_ROOT.name == "lungscope", f"repo folder is {REPO_ROOT.name!r}, must be 'lungscope'"


def test_env_not_tracked() -> None:
    tracked = git("ls-files", "-z").stdout.split("\x00")
    assert ".env" not in [t.strip() for t in tracked], ".env is tracked by git"


def test_gitkeep_tree_exists() -> None:
    """Create the folder tree from ARCHITECTURE.md §6 with a .gitkeep where empty."""
    expected = [
        "configs",
        "src/lungscope/io",
        "src/lungscope/data",
        "src/lungscope/preprocess",
        "src/lungscope/measure",
        "src/lungscope/augment",
        "src/lungscope/models",
        "src/lungscope/train",
        "src/lungscope/eval",
        "src/lungscope/explain",
        "src/lungscope/weights",
        "src/lungscope/pipeline",
        "backend",
        "frontend",
        "model_weights/detector",
        "model_weights/segmenter",
        "model_weights/classifier",
        "splits",
        "docs",
        "tests/step00/local",
        "tests/step16/remote",
    ]
    missing = [d for d in expected if not (REPO_ROOT / d).is_dir()]
    assert not missing, f"missing directories: {missing}"


# --------------------------------------------------------------- secret guard


def test_guard_ok_on_repo_files() -> None:
    """The committed configuration must be clean."""
    paths = [".env.example", ".gitignore", ".gitattributes", "scripts/precommit_guard.py"]
    result = run_guard(*paths)
    assert result.returncode == 0, result.stderr
    assert "GUARD OK" in result.stdout


def test_guard_allows_bearer_concatenation() -> None:
    """`Bearer ` + token in code is code, not a leaked credential."""
    probe = REPO_ROOT / "tmp_headers_probe.py"
    probe.write_text('headers = {"Authorization": "Bearer " + token}\n', encoding="utf-8")
    try:
        result = run_guard("tmp_headers_probe.py")
    finally:
        probe.unlink(missing_ok=True)
    assert result.returncode == 0, result.stderr
    assert "GUARD OK" in result.stdout


def test_guard_blocks_leaked_key() -> None:
    probe = REPO_ROOT / "tmp_leak.txt"
    probe.write_text(f"API_KEY={_canary()}\n", encoding="utf-8")
    try:
        result = run_guard("tmp_leak.txt")
        assert result.returncode != 0, "guard accepted a hard-coded API key"
        assert "GUARD FAIL" in result.stderr
        assert _canary() not in result.stderr, "guard printed the secret value"
    finally:
        probe.unlink(missing_ok=True)



def test_guard_unstaged_and_deleted_prints_ok() -> None:
    probe = REPO_ROOT / "tmp_leak.txt"
    probe.unlink(missing_ok=True)
    result = run_guard("tmp_leak.txt")
    assert result.returncode == 0, result.stderr
    assert "GUARD OK" in result.stdout


@pytest.mark.parametrize(
    "relative",
    [
        "data/raw/x.dcm",
        "data/a.mhd",
        "runs/x/model.pt",
        "storage/u.zip",
        "some.npz",
        "some.nii.gz",
        "notes.xml",
        ".env",
        "secrets.toml",
        "id_ed25519",
    ],
)
def test_guard_blocks_forbidden_paths(relative: str) -> None:
    result = run_guard(relative)
    assert result.returncode != 0, f"guard accepted {relative}"
    assert "GUARD FAIL" in result.stderr


def test_guard_allows_published_weights_path() -> None:
    """model_weights/**/*.pt is tracked through LFS and must pass the guard."""
    result = run_guard("model_weights/classifier/v1.pt")
    assert result.returncode == 0, result.stderr


def test_guard_blocks_oversize_file(tmp_path: Path) -> None:
    big = REPO_ROOT / "tmp_big.bin"
    big.write_bytes(b"\x00" * (6 * 1024 * 1024))
    try:
        result = run_guard("tmp_big.bin")
        assert result.returncode != 0, "guard accepted a 6 MB file"
        assert "too-large" in result.stderr
    finally:
        big.unlink(missing_ok=True)


def test_guard_blocks_private_key_header() -> None:
    probe = REPO_ROOT / "tmp_key.txt"
    # Built from parts: a literal header in this file would trip the guard itself.
    header = "-----BEGIN " + "RSA PRIVATE KEY" + "-----"
    footer = "-----END " + "RSA PRIVATE KEY" + "-----"
    probe.write_text(f"{header}\nMIIEow==\n{footer}\n", encoding="utf-8")
    try:
        result = run_guard("tmp_key.txt")
        assert result.returncode != 0
        assert "private-key-header" in result.stderr
    finally:
        probe.unlink(missing_ok=True)


def test_guard_ignores_empty_token_assignment() -> None:
    """.env.example lists empty names; that must not trip the credential rule."""
    probe = REPO_ROOT / "tmp_empty.env"
    probe.write_text("LUNGSCOPE_API_TOKEN=\nHF_TOKEN=\n", encoding="utf-8")
    try:
        result = run_guard("tmp_empty.env")
        assert result.returncode == 0, result.stderr
    finally:
        probe.unlink(missing_ok=True)


# ---------------------------------------------------------------------- files


def test_precommit_config_exists() -> None:
    text = (REPO_ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    assert "detect-secrets" in text
    assert "precommit_guard.py" in text


def test_readme_has_required_lines() -> None:
    text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "START.md" in text
    assert "not for clinical use" in text.lower()


def test_env_example_copied_to_env() -> None:
    assert (REPO_ROOT / ".env").is_file(), ".env must be created from .env.example"
    assert (REPO_ROOT / ".env.example").is_file()
