#!/usr/bin/env bash
# Run one Stage 10 reader study phase on a guarded Colab runtime.
set -euo pipefail

mode=${1:?usage: colab_step10_reader_study.sh prepare|forest|segmenter [original|expanded] [sha256]}
cohort=${2:-}
digest=${3:-}
individual_digest=${4:-}
if [[ "$mode" != prepare && "$mode" != forest && "$mode" != segmenter ]]; then
  exit 2
fi
if [[ "$mode" != prepare && ( "$cohort" != original && "$cohort" != expanded || ! "$digest" =~ ^[0-9a-f]{64}$ ) ]]; then
  exit 2
fi
if [[ "$mode" == segmenter && ! "$individual_digest" =~ ^[0-9a-f]{64}$ ]]; then
  exit 2
fi

bash scripts/colab_bootstrap.sh
source scripts/colab_env.sh
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python -u scripts/colab_training_inputs.py
if [[ "$mode" == prepare ]]; then
  python -u scripts/prepare_segmenter_reader_study.py
  exit
fi

remote=gdrive:lungscope/runs/segmenter/step10-reader-study-v1/xml-reader-v2
copy_verified() {
  local src=$1 dest=$2 sha=$3
  rclone copyto "$src" "$dest" --checksum --retries 2 --contimeout 15s --timeout 45s
  printf '%s  %s\n' "$sha" "$dest" | sha256sum --check --status
}
if [[ "$mode" == forest ]]; then
  target="$LUNGSCOPE_WEIGHTS_STAGING/individual-reader-masks.npz"
  copy_verified "$remote/individual-reader-masks.npz" "$target" "$digest"
  python -u scripts/segmenter_reader_forest.py "$target" "$digest" --cohort "$cohort"
  exit
fi

targets="$LUNGSCOPE_WEIGHTS_STAGING/$cohort-training-votes.npz"
copy_verified "$remote/$cohort-training-votes.npz" "$targets" "$digest"
initial_sha=77a7cafaf4c72e4f80fd520048388e44fbb36a977d25c64431330b0e34fb9168
initial="$LUNGSCOPE_WEIGHTS_STAGING/reader-study-initial.pt"
copy_verified "gdrive:lungscope/runs/segmenter/segmenter-near-lowrate-pos32-89-v1/weights/best-$initial_sha.pt" \
  "$initial" "$initial_sha"
split=()
if [[ "$cohort" == expanded ]]; then
  split=(--split-directory splits/step10-reader-expanded-v1)
fi
python -u scripts/nodule_experiment.py segmenter --phase full \
  --run-name "step10-all-readers-$cohort-107-v1" --device cuda --amp --epochs 8 --stop-after-epoch 1 \
  --updates-per-epoch 2059 --cover-all-training --seed 107 --recipe mix --learning-rate 0.00002 \
  --radial-jitter --near-jitter 3 0.75 --positive-weight 32 --dice-squared \
  --initialize-from "$initial" "$initial_sha" --reader-votes "$targets" "$digest" "${split[@]}"

individual="$LUNGSCOPE_WEIGHTS_STAGING/individual-reader-masks.npz"
copy_verified "$remote/individual-reader-masks.npz" "$individual" "$individual_digest"
checkpoint="$LUNGSCOPE_RUNS_DIR/step10-all-readers-$cohort-107-v1/best.pt"
model_sha=$(sha256sum "$checkpoint" | cut -d' ' -f1)
python -u scripts/segmenter_reader_forest.py "$individual" "$individual_digest" --cohort "$cohort" \
  --segmenter "$checkpoint" "$model_sha"
if [[ "$cohort" == original ]]; then
  python -u scripts/segmenter_reader_forest.py "$individual" "$individual_digest" --cohort "$cohort" \
    --segmenter "$initial" "$initial_sha"
fi
