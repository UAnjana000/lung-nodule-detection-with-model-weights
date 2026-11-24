#!/usr/bin/env bash
# Prepare sparse train-only vote targets on CPU, or train the one-interval matched T4 arm.
set -euo pipefail

mode=${1:?usage: colab_segmenter_reader_train.sh prepare|train [targets-sha256]}
if [[ "$mode" != prepare && "$mode" != train ]]; then
  exit 2
fi
if [[ "$mode" == train && ! "${2:-}" =~ ^[0-9a-f]{64}$ ]]; then
  exit 2
fi

bash scripts/colab_bootstrap.sh
source scripts/colab_env.sh
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python -u scripts/colab_training_inputs.py

if [[ "$mode" == prepare ]]; then
  python -u scripts/prepare_segmenter_reader_votes.py
  exit
fi

target_sha=$2
target_dir=gdrive:lungscope/runs/segmenter/reader-vote-native-107-v1/targets
targets="$LUNGSCOPE_WEIGHTS_STAGING/reader-vote-targets.npz"
source_sha=77a7cafaf4c72e4f80fd520048388e44fbb36a977d25c64431330b0e34fb9168
source_dir=gdrive:lungscope/runs/segmenter/segmenter-near-lowrate-pos32-89-v1/weights
initial="$LUNGSCOPE_WEIGHTS_STAGING/segmenter-reader-vote-initial.pt"
rclone copyto "$target_dir/reader-vote-targets.npz" "$targets" --checksum --retries 2 --contimeout 15s --timeout 45s
rclone copyto "$source_dir/best-$source_sha.pt" "$initial" --checksum --retries 2 --contimeout 15s --timeout 45s
printf '%s  %s\n' "$target_sha" "$targets" "$source_sha" "$initial" | sha256sum --check --status

python -u scripts/nodule_experiment.py segmenter --phase full \
  --run-name reader-vote-native-107-v1 --device cuda --amp \
  --epochs 8 --stop-after-epoch 1 --updates-per-epoch 768 --seed 107 --recipe mix \
  --learning-rate 0.00002 --radial-jitter --near-jitter 3 0.75 --positive-weight 32 \
  --dice-squared --initialize-from "$initial" "$source_sha" --reader-votes "$targets" "$target_sha"
