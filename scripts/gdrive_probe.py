"""Measure a 100 MB JarvisLabs-to-Drive copy, then pause the instance.

One resume, one pause, including on failure. The rclone token stays in
``%APPDATA%\\rclone\\rclone.conf`` and is uploaded as a file. This script never
prints that file. It does not start the full tree copy: the hours at Rs 41.31/hr
are computed from the numbers it prints, and the full copy is a separate run.
"""

from __future__ import annotations

import base64
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import idle_guard  # noqa: E402


PROBE = r"""
set -u
cfg=""
if [ -f /home/jl_fs/.secrets/rclone.conf ]; then
  cfg=/home/jl_fs/.secrets/rclone.conf
elif [ -f /home/jl_fs/.secrets/rclone.conf/rclone.conf ]; then
  cfg=/home/jl_fs/.secrets/rclone.conf/rclone.conf
fi
if [ -z "$cfg" ]; then
  echo "CONFIG_MISSING"
  exit 2
fi
chmod 600 "$cfg"
echo "CONFIG_OK bytes=$(wc -c < "$cfg")"

echo "---- layout ----"
find /home/jl_fs/data -maxdepth 2 -type d 2>/dev/null | sort

echo "---- trees ----"
for p in \
  /home/jl_fs/data/manifests \
  /home/jl_fs/data/processed/nodules \
  /home/jl_fs/data/processed/masks \
  /home/jl_fs/data/processed/detector \
  /home/jl_fs/data/bundles \
  /home/jl_fs/data/raw/luna16 \
  /home/jl_fs/data/raw/lidc_idri \
  /home/jl_fs/data/nodules.parquet
do
  if [ -e "$p" ]; then
    bytes=$(du -sb "$p" | awk '{print $1}')
    files=$(find "$p" -type f | wc -l)
    echo "TREE path=$p bytes=$bytes files=$files"
  else
    echo "TREE path=$p MISSING"
  fi
done

if ! command -v rclone >/dev/null 2>&1; then
  curl -fsSL https://rclone.org/install.sh | bash
fi
rclone version | head -n 1

src=$(find /home/jl_fs/data -type f -size +100M -print -quit || true)
if [ -z "$src" ]; then
  echo "NO_100MB_FILE"
  exit 3
fi
echo "PROBE_SRC=$src"
rm -f /tmp/probe100.bin
dd if="$src" of=/tmp/probe100.bin bs=1M count=100 status=none
bytes=$(wc -c < /tmp/probe100.bin)
start=$(python3 -c 'import time; print(time.time())')
set +e
rclone copy /tmp/probe100.bin gdrive:lungscope/_probe/ --config "$cfg" --stats-one-line --stats 15s
code=$?
set -e
end=$(python3 -c 'import time; print(time.time())')
echo "PROBE_BYTES=$bytes"
echo "PROBE_START=$start"
echo "PROBE_END=$end"
echo "PROBE_EXIT=$code"
rclone deletefile gdrive:lungscope/_probe/probe100.bin --config "$cfg" || true
rm -f /tmp/probe100.bin
echo "PROBE_DELETED=yes"
exit "$code"
"""


def _balance() -> None:
    payload = json.loads(idle_guard._jl(["status", "--json"]))
    balance = payload["balance"]["balance"]
    running = payload["resources"]["running_instances"]
    print(f"BALANCE_INR={balance} RUNNING_INSTANCES={running}")


def main() -> int:
    print(
        "JarvisLabs is retired. gdrive_probe did not call jl. "
        "Use rclone against the gdrive: remote from the workstation or Colab.",
        file=sys.stderr,
    )
    return 2


def _retired_main_body() -> int:
    conf = Path(os.environ["APPDATA"]) / "rclone" / "rclone.conf"
    if not conf.is_file():
        print("rclone.conf is missing; Drive auth is not done", file=sys.stderr)
        return 2
    print(f"CONF_BYTES={conf.stat().st_size}")
    _balance()

    payload = base64.b64encode(PROBE.encode()).decode()
    remote = (
        f"printf '%s' {payload} | base64 -d > /tmp/gdrive_probe.sh && bash /tmp/gdrive_probe.sh"
    )
    instance_id = idle_guard.ensure()

    def body(live_id: str) -> int:
        made = idle_guard.remote_exec(
            live_id,
            "mkdir -p /home/jl_fs/.secrets && chmod 700 /home/jl_fs/.secrets",
            timeout=180,
        )
        if made != 0:
            return made
        idle_guard._jl(
            ["upload", live_id, str(conf), "/home/jl_fs/.secrets/rclone.conf"],
            timeout=300,
        )
        return idle_guard.remote_exec(live_id, remote, timeout=3600)

    return idle_guard._with_pause(instance_id, body)


if __name__ == "__main__":
    sys.exit(main())
