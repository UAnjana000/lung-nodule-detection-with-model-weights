"""Step 01 gate, local half: configuration and remote-script contracts.

The GPU half (venv prefix, CUDA, filesystem writability, probe disappearance) lives
in ``tests/step01/remote`` and runs on the instance. This half needs only the
standard library, pydantic and the repo files, so it runs on the workstation.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = REPO_ROOT / "scripts"


def _require_pydantic():
    return pytest.importorskip("pydantic_settings", reason="step 01 local gate needs pydantic-settings")


def load_settings(**env: str):
    """Load Settings with a controlled environment and no cwd-relative surprises."""
    _require_pydantic()
    from lungscope.settings import Settings

    local = Path(__file__).resolve().parents[3] / "src"
    if str(local) not in os.sys.path:
        os.sys.path.insert(0, str(local))

    # Neutralise the developer's .env so each case is explicit.
    clean = {
        k: v
        for k, v in os.environ.items()
        if not k.upper().startswith(("LUNGSCOPE_", "HF_", "WANDB_"))
    }
    clean["LUNGSCOPE_ENV_FILE"] = str(REPO_ROOT / ".env.example")
    clean.update(env)
    old = dict(os.environ)
    try:
        os.environ.clear()
        os.environ.update(clean)
        return Settings()
    finally:
        os.environ.clear()
        os.environ.update(old)


# ---------------------------------------------------------------- settings API


def test_settings_resolves_all_documented_fields() -> None:
    """Every name in .env.example has a settings field."""
    _require_pydantic()
    from lungscope.settings import Settings

    example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    names = {
        line.split("=", 1)[0].strip().lower()
        for line in example.splitlines()
        if "=" in line and not line.strip().startswith("#")
    }
    fields = set(Settings.model_fields)
    missing = sorted(n for n in names if n not in fields)
    assert not missing, f"settings has no field for: {missing}"


def test_settings_paths_resolve_under_repo_root() -> None:
    settings = load_settings()
    assert settings.data_dir == (REPO_ROOT / "data").resolve() or settings.data_dir.name == "data"
    assert settings.weights_dir == REPO_ROOT / "model_weights"
    assert settings.storage_dir.name == "storage"
    assert settings.runs_dir.name == "runs"
    assert settings.repo_root == REPO_ROOT


def test_settings_absolute_override_wins() -> None:
    settings = load_settings(LUNGSCOPE_DATA_DIR="/home/jl_fs/data")
    assert str(settings.data_dir).replace("\\", "/") == "/home/jl_fs/data"


def test_settings_repr_hides_secrets() -> None:
    """`repr(get_settings())` contains no value from `.env`."""
    canaries = {
        "HF_TOKEN": "hf_canaryvalueaaaaaaaaaaaaaaaaaaaa",
        "WANDB_API_KEY": "wandbcanarybbbbbbbbbbbbbbbbbbbb",
        "LUNGSCOPE_API_TOKEN": "apicanarycccccccccccccccccccc",
    }
    settings = load_settings(**canaries)
    text = repr(settings) + str(settings)
    for name, value in canaries.items():
        assert value not in text, f"{name} leaked into repr"
    assert "***" in text


def test_settings_rejects_nothing_when_secrets_absent():
    settings = load_settings()
    assert settings.hf_token is None
    assert settings.lungscope_api_token is None


# ------------------------------------------------------------ remote scripts


@pytest.mark.parametrize(
    "name", ["remote_env.sh", "run_gate.sh", "remote_job.sh", "remote_test.sh"]
)
def test_remote_script_exists(name: str) -> None:
    assert (SCRIPTS / name).is_file(), f"missing scripts/{name}"


def test_remote_env_exports_the_fixed_paths() -> None:
    """JARVIS.md fixes these five values; nothing else may hard-code them."""
    text = (SCRIPTS / "remote_env.sh").read_text(encoding="utf-8")
    for expected in (
        "LUNGSCOPE_DATA_DIR=/home/jl_fs/data",
        "LUNGSCOPE_RUNS_DIR=/home/jl_fs/runs",
        "LUNGSCOPE_WEIGHTS_STAGING=/home/jl_fs/model_weights_staging",
        "LUNGSCOPE_STORAGE_DIR=/home/jl_fs/storage",
        "PYTHONPATH=/home/lungscope/src",
    ):
        assert expected in text, f"remote_env.sh does not export {expected}"


def test_no_jl_fs_path_is_hard_coded_in_src_or_backend() -> None:
    """Paths must come from lungscope.settings, never from a literal."""
    offenders: list[str] = []
    for folder in ("src", "backend"):
        for path in (REPO_ROOT / folder).rglob("*"):
            if path.is_file() and path.suffix in {".py", ".sh"}:
                if "/home/jl_fs" in path.read_text(encoding="utf-8", errors="replace"):
                    offenders.append(str(path.relative_to(REPO_ROOT)))
    assert not offenders, f"hard-coded /home/jl_fs in: {offenders}"


def test_run_gate_invokes_both_test_folders() -> None:
    text = (SCRIPTS / "run_gate.sh").read_text(encoding="utf-8")
    assert "tests/step${STEP}/local" in text
    assert "tests/step${STEP}/remote" in text
    assert "remote_env.sh" in text


def test_remote_job_sources_env_and_runs_module() -> None:
    text = (SCRIPTS / "remote_job.sh").read_text(encoding="utf-8")
    assert "remote_env.sh" in text
    assert 'python -m "$MODULE"' in text


def test_remote_env_recreates_pylidcrc() -> None:
    """Outside /home is reset on pause, so the config file is rewritten each run."""
    text = (SCRIPTS / "remote_env.sh").read_text(encoding="utf-8")
    assert ".pylidcrc" in text


def test_pyproject_omits_torch() -> None:
    """`jl run .` would otherwise download a second CUDA build."""
    text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    deps = text.split("dependencies = [", 1)[1].split("]", 1)[0]
    assert not re.search(r'^\s*"torch', deps, re.MULTILINE), "torch must not be a dependency"


def test_pyproject_and_requirements_list_the_same_packages() -> None:
    """requirements.txt mirrors pyproject so a standalone clone installs the same set."""
    # `tomllib` is 3.11+; the instance runs 3.10, so fall back to `tomli` and then to a
    # regex rather than letting the gate depend on a stdlib version.
    project_dependencies = _pyproject_dependencies()
    from_pyproject = {
        re.split(r"[\[<>=\s]", dep.strip())[0].lower() for dep in project_dependencies
    }
    from_requirements = {
        re.split(r"[\[=<> ]", line.strip())[0].lower()
        for line in (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    assert from_pyproject == from_requirements, (
        f"only in pyproject: {sorted(from_pyproject - from_requirements)}; "
        f"only in requirements: {sorted(from_requirements - from_pyproject)}"
    )


def _pyproject_dependencies() -> list[str]:
    text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    try:
        import tomllib  # noqa: PLC0415 - 3.11+
    except ModuleNotFoundError:
        try:
            import tomli as tomllib  # type: ignore[no-redef]  # noqa: PLC0415
        except ModuleNotFoundError:
            block = text.split("dependencies = [", 1)[1].split("]", 1)[0]
            return [
                line.strip().strip('",')
                for line in block.splitlines()
                if line.strip().startswith('"')
            ]
    return list(tomllib.loads(text)["project"]["dependencies"])


def test_environment_md_documents_the_instance() -> None:
    """Step 01 fills the real numbers; a PENDING placeholder must not pass the gate."""
    text = (REPO_ROOT / "ENVIRONMENT.md").read_text(encoding="utf-8")
    for needle in ("/home/lungscope/.venv", "jl create", "jl run"):
        assert needle in text, f"ENVIRONMENT.md does not mention {needle}"
    pending = [
        line.strip()
        for line in text.splitlines()
        if line.strip().startswith("|") and "PENDING" in line
    ]
    assert not pending, f"ENVIRONMENT.md still has unmeasured values: {pending}"
