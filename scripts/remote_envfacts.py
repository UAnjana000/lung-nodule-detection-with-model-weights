"""Print the environment facts STEP 01 needs, from the instance itself.

Run on the Jarvis machine: `.venv/bin/python scripts/remote_envfacts.py`.
Nothing here is imported by the package; it only produces the numbers that go into
`MODEL.md` and `ENVIRONMENT.md` so they are measured rather than guessed.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def _gb(path: str) -> str:
    try:
        usage = shutil.disk_usage(path)
    except OSError as exc:  # pragma: no cover - only on a machine without the mount
        return f"unavailable ({exc})"
    free = usage.free / 2**30
    total = usage.total / 2**30
    return f"{free:.1f} GB free of {total:.1f} GB ({100 * usage.free / usage.total:.0f}%)"


def main() -> int:
    print(f"python          : {sys.version.split()[0]}")
    print(f"executable      : {sys.executable}")
    print(f"prefix          : {sys.prefix}")
    print(f"platform        : {platform.platform()}")
    print(f"cpu count       : {os.cpu_count()}")

    try:
        import torch
    except ModuleNotFoundError:
        print("torch           : NOT INSTALLED")
    else:
        print(f"torch           : {torch.__version__}")
        print(f"cuda (built)    : {torch.version.cuda}")
        print(f"cuda available  : {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            print(f"gpu             : {props.name}")
            print(f"gpu memory      : {props.total_memory / 2**30:.1f} GiB")
            print(f"capability      : {props.major}.{props.minor}")

    for label in ("nvidia-smi",):
        exe = shutil.which(label)
        print(f"{label:<16}: {exe or 'not found'}")

    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        print(f"nvidia-smi says : {out.stdout.strip() or out.stderr.strip()}")
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"nvidia-smi says : unavailable ({exc})")

    home = str(Path.home())
    print(f"home            : {home}")
    print(f"repo            : {Path.cwd()}")
    for mount in ("/home/lungscope", "/home/jl_fs", "/home/jl_storage", home):
        if Path(mount).exists():
            print(f"disk {mount:<14}: {_gb(mount)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
