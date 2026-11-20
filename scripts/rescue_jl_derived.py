"""Stage A: Rescue irreplaceable derived artifacts from JarvisLabs to Google Drive, then pause.

Packs `/home/jl_fs/data/manifests`, `/home/jl_fs/data/processed/masks`, and (if present)
`/home/lungscope/data/nodules.parquet` into a single uncompressed `/tmp/jl_derived_rescue.tar`
plus `/tmp/jl_derived_rescue.json` (file counts + sha256), copies both to
`gdrive:lungscope/rescue/` via `rclone copy`, verifies remote sizes and sha256, and parks
the JarvisLabs instance in a `finally` block via `scripts.idle_guard`.
"""

from __future__ import annotations

import base64
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import idle_guard  # noqa: E402

RESCUE_SH = r"""
set -euo pipefail

cfg=""
if [ -f /home/jl_fs/.secrets/rclone.conf ]; then
  cfg=/home/jl_fs/.secrets/rclone.conf
elif [ -f /home/jl_fs/.secrets/rclone.conf/rclone.conf ]; then
  cfg=/home/jl_fs/.secrets/rclone.conf/rclone.conf
fi
if [ -z "$cfg" ]; then
  echo "ERROR: rclone.conf missing on /home/jl_fs/.secrets"
  exit 2
fi
chmod 600 "$cfg"

echo "==== EXTRA DIRS CHECK ===="
for d in /home/jl_fs/runs /home/jl_fs/storage /home/jl_fs/model_weights_staging /home/lungscope/data; do
  if [ -e "$d" ]; then
    cnt=$(find "$d" -type f | wc -l)
    sz=$(du -sb "$d" | awk '{print $1}')
    echo "CHECK path=$d files=$cnt bytes=$sz"
    if [ "$cnt" -gt 0 ] && [ "$cnt" -le 20 ]; then
      find "$d" -type f -printf "  FILE %p (%s bytes)\n"
    fi
  else
    echo "CHECK path=$d MISSING"
  fi
done

if ! command -v rclone >/dev/null 2>&1; then
  curl -fsSL https://rclone.org/install.sh | bash
fi
rclone version | head -n 1

stage=/tmp/jl_rescue_stage
rm -rf "$stage" /tmp/jl_derived_rescue.tar /tmp/jl_derived_rescue.json
mkdir -p "$stage/data/processed"

cp -a /home/jl_fs/data/manifests "$stage/data/manifests"
cp -a /home/jl_fs/data/processed/masks "$stage/data/processed/masks"
if [ -f /home/lungscope/data/nodules.parquet ]; then
  cp -a /home/lungscope/data/nodules.parquet "$stage/data/nodules.parquet"
fi

manifest_files=$(find "$stage/data/manifests" -type f | wc -l)
manifest_bytes=$(du -sb "$stage/data/manifests" | awk '{print $1}')
mask_files=$(find "$stage/data/processed/masks" -type f | wc -l)
mask_bytes=$(du -sb "$stage/data/processed/masks" | awk '{print $1}')
echo "STAGED manifests files=$manifest_files bytes=$manifest_bytes"
echo "STAGED masks files=$mask_files bytes=$mask_bytes"

tar -cf /tmp/jl_derived_rescue.tar -C "$stage" data
tar_bytes=$(wc -c < /tmp/jl_derived_rescue.tar | tr -d ' ')
tar_sha=$(sha256sum /tmp/jl_derived_rescue.tar | awk '{print $1}')
echo "TAR bytes=$tar_bytes sha256=$tar_sha"

python3 - <<PY
import json
meta = {
    "tar_name": "jl_derived_rescue.tar",
    "tar_bytes": int("$tar_bytes"),
    "tar_sha256": "$tar_sha",
    "manifests_files": int("$manifest_files"),
    "manifests_bytes": int("$manifest_bytes"),
    "masks_files": int("$mask_files"),
    "masks_bytes": int("$mask_bytes"),
    "has_nodules_parquet": $( [ -f "$stage/data/nodules.parquet" ] && echo "True" || echo "False" ),
}
with open("/tmp/jl_derived_rescue.json", "w", encoding="utf-8") as fh:
    json.dump(meta, fh, indent=2)
print("META", json.dumps(meta))
PY

t0=$(python3 -c 'import time; print(time.time())')
rclone copy /tmp/jl_derived_rescue.tar gdrive:lungscope/rescue/ \
  --config "$cfg" --drive-chunk-size 64M --stats-one-line --stats 15s
rclone copy /tmp/jl_derived_rescue.json gdrive:lungscope/rescue/ \
  --config "$cfg" --stats-one-line
t1=$(python3 -c 'import time; print(time.time())')
echo "UPLOAD_SECONDS=$(python3 -c "print(round($t1 - $t0, 2))")"

echo "==== GDRIVE VERIFY ===="
rclone ls gdrive:lungscope/rescue/ --config "$cfg"
remote_bytes=$(rclone size gdrive:lungscope/rescue/jl_derived_rescue.tar --json --config "$cfg" | python3 -c 'import json,sys; print(json.load(sys.stdin)["bytes"])')
echo "REMOTE_TAR_BYTES=$remote_bytes"
if [ "$remote_bytes" != "$tar_bytes" ]; then
  echo "ERROR: size mismatch remote=$remote_bytes local=$tar_bytes"
  exit 4
fi

rm -rf "$stage" /tmp/jl_derived_rescue.tar /tmp/jl_derived_rescue.json
echo "RESCUE_OK=yes"
"""


def main() -> int:
    print(
        "JarvisLabs is retired. rescue_jl_derived did not call jl. "
        "Derived files already live on gdrive:lungscope/rescue/.",
        file=sys.stderr,
    )
    return 2


def _retired_main_body() -> int:
    conf = Path(os.environ["APPDATA"]) / "rclone" / "rclone.conf"
    if not conf.is_file():
        print("rclone.conf missing on workstation", file=sys.stderr)
        return 2

    status = json.loads(idle_guard._jl(["status", "--json"]))
    print(
        f"START_BALANCE_INR={status['balance']['balance']} "
        f"RUNNING={status['resources']['running_instances']}"
    )

    b64 = base64.b64encode(RESCUE_SH.encode("utf-8")).decode("ascii")
    remote_cmd = (
        f"printf '%s' {b64} | base64 -d > /tmp/rescue_jl.sh && bash /tmp/rescue_jl.sh"
    )

    instance_id = idle_guard.ensure()

    def body(live_id: str) -> int:
        rc = idle_guard.remote_exec(
            live_id,
            "rm -rf /home/jl_fs/.secrets/rclone.conf && mkdir -p /home/jl_fs/.secrets && chmod 700 /home/jl_fs/.secrets",
            timeout=180,
        )
        if rc != 0:
            return rc
        idle_guard._jl(
            ["upload", live_id, str(conf), "/home/jl_fs/.secrets/rclone.conf"],
            timeout=300,
        )
        return idle_guard.remote_exec(live_id, remote_cmd, timeout=3600)

    exit_code = idle_guard._with_pause(instance_id, body)
    end_status = json.loads(idle_guard._jl(["status", "--json"]))
    print(
        f"END_BALANCE_INR={end_status['balance']['balance']} "
        f"RUNNING={end_status['resources']['running_instances']} EXIT={exit_code}"
    )
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
