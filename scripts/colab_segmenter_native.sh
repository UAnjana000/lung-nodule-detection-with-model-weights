#!/usr/bin/env bash
# One validation boundary of native-crop continuation from the preserved segmenter.
set -euo pipefail

bash scripts/colab_bootstrap.sh
source scripts/colab_env.sh
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2

source_sha=77a7cafaf4c72e4f80fd520048388e44fbb36a977d25c64431330b0e34fb9168
source_dir=gdrive:lungscope/runs/segmenter/segmenter-near-lowrate-pos32-89-v1/weights
initial="$LUNGSCOPE_WEIGHTS_STAGING/segmenter-native-initial.pt"
rclone copyto "$source_dir/best-$source_sha.pt" "$initial" --checksum --retries 2 --contimeout 15s --timeout 45s
printf '%s  %s\n' "$source_sha" "$initial" | sha256sum --check --status

rclone copyto gdrive:lungscope/rescue/jl_derived_rescue.tar /tmp/jl_derived_rescue.tar \
  --checksum --retries 2 --contimeout 15s --timeout 45s
python -u scripts/colab_training_inputs.py
printf '%s  %s\n' f2872e363f58446a1f6751b292709f4ba3728137bc0d12938616ab9fdbb57ba9 \
  "$LUNGSCOPE_DATA_DIR/nodules.parquet" | sha256sum --check --status

python -u scripts/nodule_experiment.py segmenter --phase full \
  --run-name segmenter-native-lowrate-107-colab-v1 --device cuda --amp \
  --epochs 8 --stop-after-epoch 1 --updates-per-epoch 768 --seed 107 --recipe mix \
  --learning-rate 0.00002 --radial-jitter --near-jitter 3 0.75 --positive-weight 32 \
  --dice-squared --initialize-from "$initial" "$source_sha"
