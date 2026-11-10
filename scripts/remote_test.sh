#!/usr/bin/env bash
# Workstation wrapper: send one step's gate to the instance and print the tail.
#
#   scripts/remote_test.sh 02
#
# Needs JL_INSTANCE in the environment (or `jl list` to find it) and the repo folder
# named `lungscope`. The gate itself runs in scripts/run_gate.sh on the instance.
set -euo pipefail

STEP="${1:-}"
if [ -z "$STEP" ]; then
  echo "usage: remote_test.sh <step number, e.g. 02>" >&2
  exit 2
fi

INSTANCE="${JL_INSTANCE:?set JL_INSTANCE to the machine_id (jl list --json)}"
JSON="$(jl run . --script scripts/run_gate.sh --on "$INSTANCE" --yes --json -- "$STEP")"
echo "$JSON"

RUN_ID="$(printf '%s' "$JSON" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("run_id",""))')"
if [ -z "$RUN_ID" ]; then
  echo "could not read run_id from jl output" >&2
  exit 1
fi

echo "run_id=$RUN_ID" >&2
for _ in $(seq 1 120); do
  OUT="$(jl run logs "$RUN_ID" --tail 200 2>&1 || true)"
  case "$OUT" in
    *"still running"*) sleep 5 ;;
    *) printf '%s\n' "$OUT"; exit 0 ;;
  esac
done
echo "gate did not finish within the polling window; check: jl run logs $RUN_ID --tail 200" >&2
exit 1
