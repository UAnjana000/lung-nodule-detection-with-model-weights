"""Launch a long cache build detached, then report so the caller can hang up.

`build_detector_cache` takes ~90 minutes for 863 series. Running it inside
`idle_guard.py exec` would hold the GPU open for the whole time and, worse, get killed by the
exec timeout. This starts it under `nohup` with `setsid` so it survives the SSH session
closing, prints the PID, and returns immediately. The guard can then pause the instance; the
build keeps running on the container and is polled with `probe_caches.py`.

    python scripts/launch_build.py detector --split train --split val
    python scripts/launch_build.py nodule --split val
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

LOG_DIR = Path("/home/jl_fs/data/processed")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("what", choices=["nodule", "detector"])
    parser.add_argument("--split", action="append", default=None)
    args = parser.parse_args(argv)

    splits = args.split or ["train", "val"]
    log = LOG_DIR / f"{args.what}.log"
    log.parent.mkdir(parents=True, exist_ok=True)

    command = [sys.executable, "-u", "-m", "lungscope.preprocess.build_cache", args.what]
    for split in splits:
        command += ["--split", split]

    # `setsid` detaches from the SSH session's process group so closing the connection does not
    # send SIGHUP and kill the build.
    with open(log, "ab") as handle:
        process = subprocess.Popen(
            command,
            stdout=handle,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )

    print(f"launched {' '.join(command)}")
    print(f"pid {process.pid}, log {log}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
