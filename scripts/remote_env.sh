#!/usr/bin/env bash
# Remote environment for every script that runs on the Jarvis instance.
# Source it, never execute it: `. scripts/remote_env.sh`
#
# These paths are fixed by JARVIS.md. Nothing under src/ or backend/ may hard-code
# them; they arrive through the settings fields exported here.
set -euo pipefail

export LUNGSCOPE_DATA_DIR=/home/jl_fs/data
export LUNGSCOPE_RUNS_DIR=/home/jl_fs/runs
export LUNGSCOPE_WEIGHTS_STAGING=/home/jl_fs/model_weights_staging
export LUNGSCOPE_STORAGE_DIR=/home/jl_fs/storage
# `jl run .` installs dependencies but not the package itself (no editable install),
# so `import lungscope` needs the source tree on the path.
export PYTHONPATH=/home/lungscope/src

# pylidc looks for this file in $HOME. On a container only /home survives a pause,
# and $HOME is not it, so the file is rewritten here on every run (step 04).
if [ -n "${LUNGSCOPE_DATA_DIR:-}" ]; then
  printf '[dicom]\npath = %s/raw/lidc_idri\n' "$LUNGSCOPE_DATA_DIR" > "${HOME:-/home}/.pylidcrc"
fi

# Writable roots, including the staging area the weights scripts write to.
mkdir -p \
  "$LUNGSCOPE_DATA_DIR" \
  "$LUNGSCOPE_RUNS_DIR" \
  "$LUNGSCOPE_STORAGE_DIR" \
  "$LUNGSCOPE_WEIGHTS_STAGING"

VENV=/home/lungscope/.venv
if [ -x "$VENV/bin/python" ]; then
  export PATH="$VENV/bin:$PATH"
  export VIRTUAL_ENV="$VENV"
fi
