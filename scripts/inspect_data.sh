#!/usr/bin/env bash
# Inspect the step 03 data on the instance without fighting shell quoting.
#
#   jl exec <id> -- bash /home/lungscope/scripts/inspect_data.sh
#
# Read-only: it prints what is on disk so a decision can be made from facts. Every path comes
# from LUNGSCOPE_DATA_DIR (exported by scripts/remote_env.sh), so this file names no mount
# point of its own.
set -uo pipefail

if [ -z "${LUNGSCOPE_DATA_DIR:-}" ]; then
  # shellcheck source=scripts/remote_env.sh
  . "$(dirname "$0")/remote_env.sh"
fi
DATA="${LUNGSCOPE_DATA_DIR}"
LOG_DIR="$(dirname "${DATA}")"

echo "== data root: ${DATA} =="
du -sh "${DATA}"/* 2>/dev/null

echo
echo "== LIDC-IDRI =="
echo "series folders : $(find "${DATA}/raw/lidc_idri" -mindepth 3 -maxdepth 3 -type d 2>/dev/null | wc -l)"
echo "patient folders: $(find "${DATA}/raw/lidc_idri" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | wc -l)"
echo "dcm files      : $(find "${DATA}/raw/lidc_idri" -name '*.dcm' 2>/dev/null | wc -l)"
echo "download log tail:"
tail -2 "${LOG_DIR}/lidc_download.log" 2>/dev/null

echo
echo "== LUNA16 =="
ls -la "${DATA}/raw/luna16" 2>/dev/null | tail -12
echo "mhd files      : $(find "${DATA}/raw/luna16" -name '*.mhd' 2>/dev/null | wc -l)"
echo "download log tail:"
tail -3 "${LOG_DIR}/luna16_download.log" 2>/dev/null

echo
echo "== LUNA16 splits =="
find "${DATA}/raw/luna16/splits" -maxdepth 2 2>/dev/null | head -12
for z in "${DATA}/raw/luna16/splits"/*.zip; do
  [ -f "$z" ] && echo "$(basename "$z"): $(stat -c %s "$z") bytes"
done

echo
echo "== bundle =="
find "${DATA}/bundles/lung_nodule_ct_detection" -maxdepth 2 2>/dev/null | head -16
for f in "${DATA}/bundles/lung_nodule_ct_detection/models"/*; do
  [ -f "$f" ] && echo "$(basename "$f"): $(stat -c %s "$f") bytes"
done

echo
echo "== manifests =="
ls -la "${DATA}/manifests" 2>/dev/null

echo
echo "== disk =="
df -h "${DATA}"
