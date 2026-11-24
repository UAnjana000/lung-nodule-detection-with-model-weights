#!/usr/bin/env bash
# Run the training-only reader-vote feasibility audit on a bounded CPU runtime.
set -euo pipefail

bash scripts/colab_bootstrap.sh --skip-rescue
source scripts/colab_env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

destination=gdrive:lungscope/runs/segmenter/reader-vote-probe-v1
work=/content/segmenter-reader-vote-probe
input_sha=20e1d5be10bc649e61822366ac0e949fbef4c4fe19fc088c04683b597540b629
mkdir -p "$work/inputs"
rclone copyto "$destination/reader-vote-inputs.tar" "$work/inputs.tar" --retries 2 --contimeout 15s --timeout 45s
printf '%s  %s\n' "$input_sha" "$work/inputs.tar" | sha256sum --check --status
tar -xf "$work/inputs.tar" -C "$work/inputs"

report="$work/reader-vote-report.json"
python -u scripts/audit_segmenter_reader_votes.py "$work/inputs/inputs.json" "$work/inputs/train.csv" "$report"
remote="$destination/$(basename "$report")"
rclone copyto "$report" "$remote" --immutable --checksum --retries 2 --contimeout 15s --timeout 45s
local_hash=$(sha256sum "$report" | cut -d' ' -f1)
remote_hash=$(rclone hashsum SHA-256 --download "$remote" --retries 2 --contimeout 15s --timeout 45s | cut -d' ' -f1)
[[ "$local_hash" == "$remote_hash" ]]
printf 'READER_VOTE_AUDIT_PUBLISHED %s %s\n' "$local_hash" "$remote"
