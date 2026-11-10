#!/usr/bin/env bash
# Run a long remote job (download, cache build, augmentation, training) ON THE
# INSTANCE. Never `--follow`; poll with `lungscope_jl run logs`.
#
#   jl run . --script scripts/remote_job.sh --on <id> --yes --json -- \
#       lungscope.data.download_lidc --out /home/jl_fs/data/raw/lidc_idri
#
# The first argument is the Python module; the rest are passed through unchanged.
# Run records live in ~/.jl/runs/, so poll from the machine that started the job.
set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "usage: remote_job.sh <python -m module> [args...]" >&2
  exit 2
fi

cd "$(dirname "$0")/.."
# shellcheck source=scripts/remote_env.sh
. scripts/remote_env.sh

MODULE="$1"
shift

echo "== job: python -m ${MODULE} $* =="
echo "started : $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "host    : $(hostname)"
echo

python -m "$MODULE" "$@"

echo
echo "finished: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
