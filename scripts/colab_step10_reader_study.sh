#!/usr/bin/env bash
# Run one Step 10 reader-study phase on a guarded Colab runtime.
set -euo pipefail

usage='usage: colab_step10_reader_study.sh prepare
       colab_step10_reader_study.sh forest original|expanded|both individual_sha
       colab_step10_reader_study.sh segmenter original|expanded vote_sha individual_sha
       colab_step10_reader_study.sh segmenter both original_vote_sha individual_sha expanded_vote_sha'
mode=${1:?$usage}
cohort=${2:-}
digest=${3:-}
individual_digest=${4:-}
expanded_digest=${5:-}
invalid_arguments() {
  printf '%s\n' "$usage" >&2
  exit 2
}
if [[ "$mode" != prepare ]]; then
  [[ "$mode" == forest || "$mode" == segmenter ]] || invalid_arguments
  [[ "$cohort" == original || "$cohort" == expanded || "$cohort" == both ]] || invalid_arguments
  [[ "$digest" =~ ^[0-9a-f]{64}$ ]] || invalid_arguments
  if [[ "$mode" == segmenter ]]; then
    [[ "$individual_digest" =~ ^[0-9a-f]{64}$ ]] || invalid_arguments
    if [[ "$cohort" == both ]]; then
      [[ "$expanded_digest" =~ ^[0-9a-f]{64}$ ]] || invalid_arguments
    fi
  fi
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
cohorts=("$cohort")
if [[ "$cohort" == both ]]; then
  cohorts=(original expanded)
fi
individual="$LUNGSCOPE_WEIGHTS_STAGING/individual-reader-masks.npz"
if [[ "$mode" == forest ]]; then
  copy_verified "$remote/individual-reader-masks.npz" "$individual" "$digest"
  for arm in "${cohorts[@]}"; do
    python -u scripts/segmenter_reader_forest.py "$individual" "$digest" --cohort "$arm"
  done
  exit
fi

initial_sha=77a7cafaf4c72e4f80fd520048388e44fbb36a977d25c64431330b0e34fb9168
initial="$LUNGSCOPE_WEIGHTS_STAGING/reader-study-initial.pt"
copy_verified "gdrive:lungscope/runs/segmenter/segmenter-near-lowrate-pos32-89-v1/weights/best-$initial_sha.pt" \
  "$initial" "$initial_sha"
copy_verified "$remote/individual-reader-masks.npz" "$individual" "$individual_digest"
for arm in "${cohorts[@]}"; do
  vote_sha="$digest"
  split=()
  if [[ "$arm" == expanded ]]; then
    split=(--split-directory splits/step10-reader-expanded-v1)
  fi
  if [[ "$arm" == expanded && "$cohort" == both ]]; then
    vote_sha="$expanded_digest"
  fi
  targets="$LUNGSCOPE_WEIGHTS_STAGING/$arm-training-votes.npz"
  copy_verified "$remote/$arm-training-votes.npz" "$targets" "$vote_sha"
  run_name="step10-all-readers-$arm-107-v1"
  python -u scripts/nodule_experiment.py segmenter --phase full \
    --run-name "$run_name" --device cuda --amp --epochs 8 --stop-after-epoch 1 \
    --updates-per-epoch 2059 --cover-all-training --seed 107 --recipe mix --learning-rate 0.00002 \
    --radial-jitter --near-jitter 3 0.75 --positive-weight 32 --dice-squared \
    --initialize-from "$initial" "$initial_sha" --reader-votes "$targets" "$vote_sha" "${split[@]}"

  checkpoint="$LUNGSCOPE_RUNS_DIR/$run_name/best.pt"
  model_sha=$(sha256sum "$checkpoint" | cut -d' ' -f1)
  python -u scripts/segmenter_reader_forest.py "$individual" "$individual_digest" --cohort "$arm" \
    --segmenter "$checkpoint" "$model_sha"
  if [[ "$arm" == original ]]; then
    python -u scripts/segmenter_reader_forest.py "$individual" "$individual_digest" --cohort "$arm" \
      --segmenter "$initial" "$initial_sha"
  fi
done
