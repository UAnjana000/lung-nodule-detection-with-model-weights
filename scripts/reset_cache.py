"""Stop any running cache build and clear one cache directory.

Used twice in step 06: once for the detector volumes written with cubic interpolation, and once
for the nodule cubes whose mask geometry was reconstructed wrongly (mask volumes were ~60x too
large because `_mask_scan` omitted the axis flip). In both cases the files look plausible but
are wrong, so the honest move is to delete and rebuild rather than keep them.

    python scripts/reset_cache.py nodule
    python scripts/reset_cache.py detector
    python scripts/reset_cache.py both
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
from pathlib import Path

PATTERNS = {
    "nodule": ("*.npz",),
    "detector": ("*.nii.gz", "*.boxes.json"),
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("what", choices=["nodule", "detector", "both"])
    parser.add_argument("--keep-builds", action="store_true", help="do not stop running builds")
    args = parser.parse_args(argv)

    if not args.keep_builds:
        out = subprocess.run(
            ["ps", "-eo", "pid,args"], capture_output=True, text=True, check=False
        ).stdout
        killed = 0
        for line in out.splitlines():
            if "build_cache" in line and "grep" not in line:
                pid = int(line.split()[0])
                try:
                    os.kill(pid, signal.SIGTERM)
                    killed += 1
                    print(f"stopped pid {pid}")
                except ProcessLookupError:
                    pass
        print(f"stopped {killed} process(es)")

    from lungscope.config import get_config

    config = get_config()
    kinds = ["nodule", "detector"] if args.what == "both" else [args.what]
    for kind in kinds:
        directory = config.cache_dir(kind)
        if not directory.is_dir():
            print(f"{kind}: {directory} does not exist")
            continue
        removed = 0
        for pattern in PATTERNS[kind]:
            for path in directory.glob(pattern):
                path.unlink()
                removed += 1
        print(f"{kind}: removed {removed} files from {directory}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
