"""Step 04 gate (local): do the code compile and the documented names resolve?

The remote gate is expensive: resuming the instance and uploading the tree takes minutes, so a
typo must never be found there. On 2026-11-10 a missing newline between two statements cost a
full upload-and-fail cycle. This file is the cheap check that runs first.

It verifies syntax across `src/` and `scripts/`, that the API STEPS.md promises exists, and that
the house rules about paths hold.
"""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def _python_files() -> list:
    """Every first-party Python file, excluding caches."""
    files: list = []
    for root in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
        if not root.is_dir():
            continue
        files.extend(
            path for path in sorted(root.rglob("*.py")) if "__pycache__" not in path.parts
        )
    return files


def test_every_file_parses() -> None:
    """A syntax error costs a resume-and-upload cycle to discover remotely."""
    failures = []
    for path in _python_files():
        try:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except SyntaxError as exc:
            failures.append(f"{path.relative_to(REPO_ROOT)}:{exc.lineno}: {exc.msg}")
    assert not failures, "syntax errors:\n  " + "\n  ".join(failures)


def test_the_step04_api_exists() -> None:
    """The functions STEPS.md promises must be importable from the modules it names."""
    promised = {
        "lungscope.data.lidc": [
            "cluster_nodules",
            "consensus_mask",
            "resolve_labels",
            "build_nodule_table",
        ],
        "lungscope.data.luna": ["load_luna_annotations"],
    }
    missing = []
    for module_name, functions in promised.items():
        spec = importlib.util.find_spec(module_name)
        if spec is None:
            missing.append(f"{module_name} (module missing)")
            continue
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)  # type: ignore[union-attr]
        except Exception as exc:  # noqa: BLE001
            missing.append(f"{module_name} (import failed: {type(exc).__name__}: {exc})")
            continue
        missing.extend(
            f"{module_name}.{function}"
            for function in functions
            if not hasattr(module, function)
        )
    assert not missing, f"promised API is missing: {missing}"


def test_lidc_reexports_build_nodule_table():
    """STEPS.md names `lidc.build_nodule_table`, so that name must work.

    The implementation lives in `lungscope.data.build_nodules` because it needs pandas at call
    time; re-exporting keeps the documented name valid instead of asking readers to know about a
    second module.
    """
    from lungscope.data import lidc

    assert callable(lidc.build_nodule_table)


def test_no_module_hardcodes_the_remote_mount() -> None:
    """JARVIS.md forbids `/home/jl_fs` outside `scripts/`; paths come from settings."""
    offenders = []
    for path in (REPO_ROOT / "src").rglob("*.py"):
        if "/home/jl_fs" in path.read_text(encoding="utf-8"):
            offenders.append(path.name)
    assert not offenders, f"hard-coded mount point in: {offenders}"


def test_settings_supply_every_path_the_step_needs() -> None:
    """`data/`, `manifests/` and `processed/` must resolve through settings, not be hard-coded.

    The value may legitimately *be* the remote mount on the instance -- that is what
    `LUNGSCOPE_DATA_DIR` exports there. What must not happen is the module naming it; that is
    checked separately by `test_no_module_hardcodes_the_remote_mount`. Here the point is only
    that every path exists as a resolved `Path`.
    """
    from lungscope.settings import get_settings

    settings = get_settings()
    for name in ("data_dir", "raw_dir", "processed_dir", "manifests_dir"):
        value = getattr(settings, name)
        assert isinstance(value, Path), f"{name} is not a Path"
        assert str(value), f"{name} is empty"
