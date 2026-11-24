#!/usr/bin/env bash
# Stage B / Session Bootstrap: idempotent rclone + Python venv setup on Google Colab.
# Uses `uv venv --seed --system-site-packages` + `pip install` so the venv reuses the
# Colab image's pre-installed torch/CUDA/scientific stack (~150 MB overlay instead of
# a 6 GB duplicate), and archives in 64 MB parts for 8-way parallel rclone Drive sync.
set -euo pipefail

RCLONE_CFG="/root/.config/rclone/rclone.conf"
if [ ! -f "$RCLONE_CFG" ]; then
  echo "ERROR: $RCLONE_CFG missing"
  exit 2
fi

if ! command -v rclone >/dev/null 2>&1; then
  curl -fsSL https://downloads.rclone.org/rclone-current-linux-amd64.zip -o /tmp/rclone.zip
  unzip -q -j /tmp/rclone.zip "*/rclone" -d /usr/local/bin/
  chmod 0755 /usr/local/bin/rclone
  rm -f /tmp/rclone.zip
fi

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

PY_TAG="$(python3 -c 'import sys; print(f"cp{sys.version_info.major}{sys.version_info.minor}")')"
VENV_REMOTE="gdrive:lungscope/venv/${PY_TAG}"

echo "== colab bootstrap (${PY_TAG}) =="
echo "OS     : $(uname -srm)"
echo "CPUs   : $(nproc)"
echo "RAM    : $(free -h | awk '/^Mem:/ {print $2 " total, " $7 " avail"}')"
echo "Disk   : $(df -h /content | awk 'NR==2 {print $4 " free of " $2 " (" $5 " used)"}')"
echo "rclone : $(rclone version | head -n 1)"
echo "uv     : $(uv --version)"

if [ ! -x /content/venv/bin/python ]; then
  if rclone lsf "${VENV_REMOTE}/READY" --config "$RCLONE_CFG" 2>/dev/null | grep -q "READY"; then
    echo "[bootstrap] restoring cached venv (${PY_TAG}) from ${VENV_REMOTE}..."
    t_restore0=$(python3 -c 'import time; print(time.time())')
    uv venv --seed --system-site-packages --python python3 /content/venv
    rm -rf /tmp/venv_parts && mkdir -p /tmp/venv_parts
    rclone copy "${VENV_REMOTE}/parts" /tmp/venv_parts --config "$RCLONE_CFG" --transfers 1 --tpslimit 2 --drive-chunk-size 64M
    cat /tmp/venv_parts/part_* | tar -xzf - -C /content/venv
    rm -rf /tmp/venv_parts
    t_restore1=$(python3 -c 'import time; print(time.time())')
    python3 -c "print(f'[bootstrap] restored venv in {$t_restore1 - $t_restore0:.2f}s')"
  else
    echo "[bootstrap] building lean /content/venv (${PY_TAG}, --seed --system-site-packages)..."
    t_build0=$(python3 -c 'import time; print(time.time())')
    uv venv --seed --system-site-packages --python python3 /content/venv
    /content/venv/bin/pip install --no-cache-dir -q -r /content/lungscope/requirements.txt
    t_build1=$(python3 -c 'import time; print(time.time())')
    venv_mb=$(du -sm /content/venv | awk '{print $1}')
    python3 -c "print(f'[bootstrap] built lean venv ({int($venv_mb)} MiB) in {$t_build1 - $t_build0:.2f}s')"

    echo "[bootstrap] archiving lean venv to ${VENV_REMOTE} (parallel 64M parts)..."
    t_up0=$(python3 -c 'import time; print(time.time())')
    rm -rf /tmp/venv_parts && mkdir -p /tmp/venv_parts
    tar -czf - -C /content/venv . | split -b 64M - /tmp/venv_parts/part_
    rclone purge "${VENV_REMOTE}" --config "$RCLONE_CFG" 2>/dev/null || true
    rclone copy /tmp/venv_parts "${VENV_REMOTE}/parts" --config "$RCLONE_CFG" --transfers 1 --tpslimit 2 --drive-chunk-size 64M
    /content/venv/bin/pip freeze > /tmp/requirements.colab.lock
    echo "ok" > /tmp/READY
    rclone copy /tmp/requirements.colab.lock "${VENV_REMOTE}/" --config "$RCLONE_CFG"
    rclone copy /tmp/READY "${VENV_REMOTE}/" --config "$RCLONE_CFG"
    rm -rf /tmp/venv_parts /tmp/requirements.colab.lock /tmp/READY
    t_up1=$(python3 -c 'import time; print(time.time())')
    python3 -c "print(f'[bootstrap] uploaded venv archive in {$t_up1 - $t_up0:.2f}s')"
  fi
fi

export PYTHONPATH="/content/lungscope/src"
/content/venv/bin/python - <<'PY'
import importlib, sys

mods = [
    "torch",
    "monai",
    "ignite",
    "fire",
    "SimpleITK",
    "pydicom",
    "pylidc",
    "nibabel",
    "numpy",
    "scipy",
    "skimage",
    "sklearn",
    "pandas",
    "pyarrow",
    "lxml",
    "yaml",
    "pydantic",
    "pydantic_settings",
    "fastapi",
    "idc_index",
    "pytest",
    "lungscope",
]
print("==== VERIFIED IMPORTS ====")
print(f"Python               {sys.version.split()[0]} ({sys.executable})")
for m in mods:
    mod = importlib.import_module(m)
    ver = getattr(mod, "__version__", "installed")
    print(f"OK   {m:20s} {ver}")

import torch
print(f"CUDA_AVAILABLE       {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU_NAME             {torch.cuda.get_device_name(0)}")
PY

if [[ "${1:-}" == "--skip-rescue" ]]; then
  echo "BOOTSTRAP_OK=yes"
  exit 0
fi

echo "== GDRIVE PULL SPEED & RESCUE CHECK =="
t0=$(python3 -c 'import time; print(time.time())')
rclone copy gdrive:lungscope/rescue/jl_derived_rescue.tar /tmp/ --config "$RCLONE_CFG" --drive-chunk-size 64M
t1=$(python3 -c 'import time; print(time.time())')
sz=$(wc -c < /tmp/jl_derived_rescue.tar | tr -d ' ')
sha=$(sha256sum /tmp/jl_derived_rescue.tar | awk '{print $1}')
python3 -c "dt=max(0.001, $t1-$t0); print(f'COLAB_GDRIVE_PULL bytes=$sz sha256=$sha seconds={dt:.2f} mib_s={($sz/1048576)/dt:.2f}')"
echo "  leaving /tmp/jl_derived_rescue.tar for the step that unpacks it"
echo "BOOTSTRAP_OK=yes"
