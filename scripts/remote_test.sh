#!/usr/bin/env bash
# Workstation wrapper: send one step's gate to the instance and print the tail.
#
#   scripts/remote_test.sh 02
#
# This resumes the instance if it is parked and pauses it again when the gate ends -- passing
# or failing. The L4 bills at Rs 41.31/hr while Running, and the data filesystem only attaches
# to an IN2 GPU instance, so holding the GPU between gates is the most expensive habit this
# project can have. `scripts/idle_guard.py` owns that lifecycle; this script must not call
# `jl run` itself.
set -euo pipefail

STEP="${1:-}"
if [ -z "$STEP" ]; then
  echo "usage: remote_test.sh <step number, e.g. 02>" >&2
  exit 2
fi

cd "$(dirname "$0")/.."
PY="$(command -v python3 || command -v python)"

exec "$PY" scripts/idle_guard.py gate "$STEP"
