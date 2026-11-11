"""Stop the running detector build and clear what it wrote.

The first detector build used cubic interpolation (`ndimage.zoom(..., order=3)`), which is
neither what the bundle's `Spacingd` does (linear) nor fast enough for 863 volumes. The 93
files it produced are therefore not the documented preprocessing and must not be kept, or the
cache would mix two different interpolators.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path


def main() -> int:
    out = subprocess.run(
        ["ps", "-eo", "pid,args"], capture_output=True, text=True, check=False
    ).stdout
    killed = 0
    for line in out.splitlines():
        if "build_cache detector" in line and "grep" not in line:
            pid = int(line.split()[0])
            try:
                os.kill(pid, signal.SIGTERM)
                killed += 1
                print(f"stopped pid {pid}")
            except ProcessLookupError:
                pass
    print(f"stopped {killed} process(es)")

    from lungscope.config import get_config

    directory = get_config().cache_dir("detector")
    if directory.is_dir():
        removed = 0
        for path in list(directory.glob("*.nii.gz")) + list(directory.glob("*.boxes.json")):
            path.unlink()
            removed += 1
        print(f"removed {removed} files from {directory}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
