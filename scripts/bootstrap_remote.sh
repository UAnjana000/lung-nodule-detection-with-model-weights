#!/bin/sh
# Lay the uploaded tree down at /home/lungscope and build the project venv.
# Used because `jl run .` needs rsync, which the Windows workstation does not have.
set -e

SRC=/home/lungscope/lungscope
if [ -d "$SRC" ]; then
  cp -a "$SRC"/. /home/lungscope/
  rm -rf "$SRC"
fi

cd /home/lungscope
echo "=== tree ==="
ls -1 /home/lungscope | head -30

echo "=== python ==="
python --version
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available())"

echo "=== creating venv ==="
python -m venv --system-site-packages /home/lungscope/.venv
/home/lungscope/.venv/bin/python -m pip install --quiet --upgrade pip
echo "venv python: $(/home/lungscope/.venv/bin/python --version)"
echo "venv prefix: $(/home/lungscope/.venv/bin/python -c 'import sys; print(sys.prefix)')"
echo "venv sees torch: $(/home/lungscope/.venv/bin/python -c 'import torch; print(torch.__version__)' 2>&1)"
