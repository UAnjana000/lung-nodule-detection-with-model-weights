#!/usr/bin/env bash
# Execute one step's gate ON THE INSTANCE. Invoked by `jl run . --script`.
#
#   jl run . --script scripts/run_gate.sh --on <id> --yes --json -- 02
#
# Locally you never run this: use `scripts/remote_test.sh <NN>` (a workstation
# wrapper) which sends this script to the instance and prints the log tail.
set -euo pipefail

STEP="${1:-}"
if [ -z "$STEP" ]; then
  echo "usage: run_gate.sh <step number, e.g. 02>" >&2
  exit 2
fi

cd "$(dirname "$0")/.."
# shellcheck source=scripts/remote_env.sh
. scripts/remote_env.sh

echo "== gate: step ${STEP} =="
echo "python : $(command -v python)"
echo "prefix : $(python -c 'import sys; print(sys.prefix)')"
echo "pythonpath: ${PYTHONPATH}"
echo

# Both folders, because a gate passes only when local and remote both pass.
python -m pytest "tests/step${STEP}/local" "tests/step${STEP}/remote" -v --no-header
