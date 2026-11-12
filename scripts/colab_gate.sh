#!/usr/bin/env bash
# Run a step's remote gate on Google Colab (and local half if desired).
set -euo pipefail

STEP_RAW="${1:?usage: colab_gate.sh <step_number>}"
STEP="$(printf '%02d' "$((10#$STEP_RAW))")"

cd /content/lungscope
# shellcheck source=scripts/colab_env.sh
source scripts/colab_env.sh

echo "== colab gate: step ${STEP} =="
echo "python     : $(command -v python)"
echo "version    : $(python --version)"
echo "data_dir   : ${LUNGSCOPE_DATA_DIR}"
echo "pythonpath : ${PYTHONPATH}"

TARGETS=()
if [ -d "tests/step${STEP}/local" ] && compgen -G "tests/step${STEP}/local/test_*.py" > /dev/null; then
  TARGETS+=("tests/step${STEP}/local")
fi
if [ -d "tests/step${STEP}/remote" ] && compgen -G "tests/step${STEP}/remote/test_*.py" > /dev/null; then
  TARGETS+=("tests/step${STEP}/remote")
fi

if [ "${#TARGETS[@]}" -eq 0 ]; then
  echo "no gate tests in tests/step${STEP}/{local,remote}"
  exit 0
fi

python -m pytest "${TARGETS[@]}" -q
