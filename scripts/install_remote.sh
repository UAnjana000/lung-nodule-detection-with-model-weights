#!/bin/sh
# Install the project dependencies into /home/lungscope/.venv.
# `jl run .` normally does this, but it needs rsync on the workstation, which the
# Windows box lacks, so the venv is built here instead.
set -e

VENV=/home/lungscope/.venv
cd /home/lungscope

echo "=== pip install from pyproject (torch excluded, template supplies it) ==="
"$VENV/bin/python" -m pip install --quiet --upgrade pip wheel setuptools

# Install the declared dependencies. `--no-build-isolation` is avoided so wheels are
# used where they exist.
"$VENV/bin/python" -m pip install --no-input $(grep -v '^#' requirements.txt | grep -v '^$' | tr '\n' ' ') 2>&1 | tail -25

echo "=== verify imports ==="
"$VENV/bin/python" - <<'PY'
import importlib, sys
sys.path.insert(0, "/home/lungscope/src")
mods = ["monai", "SimpleITK", "pydicom", "fastapi", "numpy", "scipy",
        "pandas", "pydantic", "pydantic_settings", "sklearn", "skimage",
        "lxml", "yaml", "torch", "lungscope"]
for m in mods:
    try:
        mod = importlib.import_module(m)
        v = getattr(mod, "__version__", "?")
        print(f"OK   {m:20s} {v}")
    except Exception as e:
        print(f"FAIL {m:20s} {type(e).__name__}: {e}")
PY
