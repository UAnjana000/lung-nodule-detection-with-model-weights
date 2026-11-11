"""Report where the step 06 caches stand, without needing shell quoting.

Run on the instance: ``python scripts/probe_caches.py``. Prints the counts the gate cares
about (cached nodules per split, cached series) so a build can be watched without reading a
log file that is still buffered.
"""

from __future__ import annotations

import sys
from pathlib import Path


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(line_buffering=True)  # type: ignore[attr-defined]

    from lungscope.config import get_config
    from lungscope.data.splits import load_split
    from lungscope.settings import get_settings

    import pandas as pd

    config = get_config()
    settings = get_settings()

    nodule_dir = config.cache_dir("nodule")
    detector_dir = config.cache_dir("detector")
    cached_nodules = {p.stem for p in nodule_dir.glob("*.npz")} if nodule_dir.is_dir() else set()
    cached_series = (
        {p.name[: -len(".nii.gz")] for p in detector_dir.glob("*.nii.gz")}
        if detector_dir.is_dir()
        else set()
    )

    table = pd.read_parquet(settings.repo_root / "data" / "nodules.parquet")
    manifest = pd.read_parquet(settings.manifests_dir / "scans.parquet")

    print(f"instances seen: machine_id={_machine_id()}")
    print(f"nodule cache  : {len(cached_nodules):,} files")
    print(f"detector cache: {len(cached_series):,} volumes")
    print()
    for split in ("train", "val"):
        patients = set(load_split(split)["patient_id"].astype(str))
        wanted = set(
            table[table["patient_id"].astype(str).isin(patients)]["nodule_uid"].astype(str)
        )
        series = set(
            manifest[manifest["patient_id"].astype(str).isin(patients)]["series_uid"].astype(str)
        )
        print(
            f"{split:5s}: nodules {len(wanted & cached_nodules):5d}/{len(wanted):5d}  "
            f"series {len(series & cached_series):4d}/{len(series):4d}"
        )

    # Running processes, so a finished build is obvious.
    try:
        import subprocess

        out = subprocess.run(
            ["ps", "-eo", "args"], capture_output=True, text=True, check=False
        ).stdout
        running = [line for line in out.splitlines() if "build_cache" in line and "probe" not in line]
        print(f"\nbuild processes still running: {len(running)}")
    except Exception:  # noqa: BLE001 - ps may be absent outside Linux
        pass
    return 0


def _machine_id() -> str:
    import os

    return os.environ.get("JL_INSTANCE", "?")


if __name__ == "__main__":
    sys.exit(main())
