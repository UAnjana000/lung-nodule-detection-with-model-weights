#!/usr/bin/env bash
# Run the frozen-feature solidity scope study inside the Colab guard.
set -euo pipefail

bash scripts/colab_bootstrap.sh
source scripts/colab_env.sh
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1

root=gdrive:lungscope/runs
classifier="$root/classifier/classifier-soft-solidity-teacher-59-v1"
reader_study="$root/segmenter/step10-reader-study-v1"
study=solidity-scope-frozen-features-v1
work="$LUNGSCOPE_RUNS_DIR/$study"
output="$reader_study/${study}-results"
version=teacher59-epoch03-val412-20261122
weight_sha=cf2a18d073423801cecab650d15a52a07a500d68ee92d0afcfd64ac690857cb5
reference="$work/validation-epoch-003.json"
annotation="$work/ground-glass-annotation-audit-v1.json"
geometry="$work/solidity-scope-baseline-v2.json"
features="$work/registered-pool-features.npz"
mkdir -p "$work" model_weights/classifier

download() {
    local remote=$1 path=$2 hash=$3
    rclone copyto "$remote" "$path" --checksum --retries 2 --contimeout 15s --timeout 45s
    printf '%s  %s\n' "$hash" "$path" | sha256sum --check --status
}

publish() {
    local path=$1 name digest readback
    name="$(basename "$path")"
    digest="$(sha256sum "$path" | cut -d' ' -f1)"
    rclone copyto "$path" "$output/$name" --immutable --checksum --retries 2 --contimeout 15s --timeout 45s
    readback="$(rclone hashsum SHA-256 --download "$output/$name")"
    [[ "${readback%% *}" == "$digest" ]]
    printf 'SCOPE_PUBLISHED %s %s\n' "$name" "$digest"
}

download "$classifier/weights/best-$weight_sha.pt" "model_weights/classifier/$version.pt" "$weight_sha"
download "$classifier/validation-epoch-003.json" "$reference" 36c0eb4924bac010309672c67df68fcd1697db28d0081f35c89306373360d05f
download "$reader_study/xml-reader-v2/ground-glass-annotation-audit-v1.json" "$annotation" 86aa40e62588c6a917f69de7dd88a22a4474dc74db1a502dfe04860036854671
download "$reader_study/solidity-scope-baseline-v2.json" "$geometry" c0f7a5132f1cb7e0615604dbaeb0b63d5cbc12cd4ddf2df248a4771aa77b86d4
python -u scripts/colab_training_inputs.py
python -u scripts/evaluate_solidity_scope.py extract --out "$features"
publish "$features"
feature_sha="$(sha256sum "$features" | cut -d' ' -f1)"
python -u scripts/evaluate_solidity_scope.py evaluate "$features" "$feature_sha" "$reference" "$annotation" "$geometry" \
    --out "$work/comparison"
for name in solidity-scope-heads.json solidity-scope-cases.json solidity-scope-report.json; do
    publish "$work/comparison/$name"
done
