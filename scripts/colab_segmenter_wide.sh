#!/usr/bin/env bash
# One matched training interval with a wider SegResNet initialized from the retained candidate.
set -euo pipefail

bash scripts/colab_bootstrap.sh
source scripts/colab_env.sh
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2

source_sha=77a7cafaf4c72e4f80fd520048388e44fbb36a977d25c64431330b0e34fb9168
source_dir=gdrive:lungscope/runs/segmenter/segmenter-near-lowrate-pos32-89-v1/weights
narrow="$LUNGSCOPE_WEIGHTS_STAGING/segmenter-native-initial.pt"
wide="$LUNGSCOPE_WEIGHTS_STAGING/segmenter-wide-initial.pt"
initialization="$LUNGSCOPE_WEIGHTS_STAGING/widening-initialization.json"
anchors="$LUNGSCOPE_WEIGHTS_STAGING/widening-anchors.json"
destination=gdrive:lungscope/runs/segmenter/segmenter-widened-native-107-v1/initialization

rclone copyto "$source_dir/best-$source_sha.pt" "$narrow" --checksum --retries 2 --contimeout 15s --timeout 45s
printf '%s  %s\n' "$source_sha" "$narrow" | sha256sum --check --status
python -u scripts/colab_training_inputs.py
printf '%s  %s\n' f2872e363f58446a1f6751b292709f4ba3728137bc0d12938616ab9fdbb57ba9 \
  "$LUNGSCOPE_DATA_DIR/nodules.parquet" | sha256sum --check --status

python -u scripts/widen_segmenter.py "$narrow" --sha256 "$source_sha" --out "$wide" --noise 0.002 --seed 107 \
  | tail -n 1 | tee "$initialization"
anchor_status=0
python -u evaluation_inputs/colab-wide-anchor-v1.py "$narrow" "$wide" "$anchors" || anchor_status=$?
for file in "$wide" "$initialization" "$anchors"; do
  remote="$destination/$(basename "$file")"
  rclone copyto "$file" "$remote" --immutable --checksum --retries 2 --contimeout 15s --timeout 45s
  local_hash=$(sha256sum "$file" | cut -d' ' -f1)
  remote_hash=$(rclone hashsum SHA-256 "$remote" --retries 2 --contimeout 15s --timeout 45s | cut -d' ' -f1)
  [[ "$local_hash" == "$remote_hash" ]]
  printf 'WIDE_INITIALIZATION_PUBLISHED %s %s\n' "$local_hash" "$remote"
done
if (( anchor_status != 0 )); then
  exit "$anchor_status"
fi

wide_sha=$(sha256sum "$wide" | cut -d' ' -f1)
python -u scripts/nodule_experiment.py segmenter --phase full \
  --run-name segmenter-widened-native-107-v1 --device cuda --amp \
  --epochs 8 --stop-after-epoch 1 --updates-per-epoch 768 --seed 107 --recipe mix \
  --learning-rate 0.00002 --radial-jitter --near-jitter 3 0.75 --positive-weight 32 \
  --dice-squared --segmenter-filters 16 --initialize-from "$wide" "$wide_sha"
