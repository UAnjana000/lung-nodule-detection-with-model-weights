#!/usr/bin/env bash
# Environment setup sourced by every Google Colab remote script.
# Mirrors scripts/remote_env.sh without hardcoding /home/jl_fs.
set -euo pipefail

export LUNGSCOPE_ROOT="${LUNGSCOPE_ROOT:-/content/lungscope_data}"
export LUNGSCOPE_DATA_DIR="${LUNGSCOPE_DATA_DIR:-${LUNGSCOPE_ROOT}/data}"
export LUNGSCOPE_RUNS_DIR="${LUNGSCOPE_RUNS_DIR:-${LUNGSCOPE_ROOT}/runs}"
export LUNGSCOPE_WEIGHTS_STAGING="${LUNGSCOPE_WEIGHTS_STAGING:-${LUNGSCOPE_ROOT}/model_weights_staging}"
export LUNGSCOPE_STORAGE_DIR="${LUNGSCOPE_STORAGE_DIR:-${LUNGSCOPE_ROOT}/storage}"
export PYTHONPATH="/content/lungscope/src${PYTHONPATH:+:${PYTHONPATH}}"

mkdir -p \
  "$LUNGSCOPE_DATA_DIR" \
  "$LUNGSCOPE_RUNS_DIR" \
  "$LUNGSCOPE_WEIGHTS_STAGING" \
  "$LUNGSCOPE_STORAGE_DIR"

# Activate persistent Colab venv if unpacked, otherwise use system python.
if [ -x /content/venv/bin/python ]; then
  export PATH="/content/venv/bin:${PATH}"
fi

# Rewrite ~/.pylidcrc on every session start so pylidc sees the active DICOM folder.
cat > "${HOME}/.pylidcrc" <<EOF
[dicom]
path = ${LUNGSCOPE_DATA_DIR}/raw/lidc_idri
warn = False
EOF
