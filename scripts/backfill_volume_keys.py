"""Backfill the volume keys into an existing nodule cache, without recropping.

`_write_nodule` now stores the volume of the *crop* under `volume_mm3` and keeps the source
grid's volume under `source_volume_mm3`. Cubes written before that change carry the source volume
under `volume_mm3` and have no `source_volume_mm3`.

Recropping 2,388 nodules to add two numbers would cost 40 minutes of instance time, so this
rewrites each archive in place instead: the old `volume_mm3` is the source volume, and the crop
volume is `mask.sum() * prod(spacing_xyz)`, both already available.

    python scripts/backfill_volume_keys.py --dry-run
    python scripts/backfill_volume_keys.py
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)

    import numpy as np

    from lungscope.config import get_config

    directory = get_config().cache_dir("nodule")
    files = sorted(directory.glob("*.npz"))
    if not files:
        print(f"no archives in {directory}")
        return 1
    if args.limit:
        files = files[: args.limit]

    already = written = 0
    for index, path in enumerate(files, start=1):
        with np.load(path) as payload:
            keys = set(payload.files)
            if "source_volume_mm3" in keys:
                already += 1
                continue
            arrays = {key: payload[key] for key in payload.files}

        mask = np.asarray(arrays["mask"], dtype=np.uint8)
        spacing = np.asarray(arrays["spacing_xyz"], dtype=np.float64)
        crop_volume = float(mask.astype(bool).sum()) * float(np.prod(spacing))

        arrays["source_volume_mm3"] = np.asarray(float(arrays["volume_mm3"]))
        arrays["volume_mm3"] = np.asarray(crop_volume)
        arrays["n_voxels"] = np.asarray(int(mask.astype(bool).sum()))

        if args.dry_run:
            written += 1
        else:
            # Write beside the target and replace, so an interrupted run never leaves a
            # half-written archive where a valid one used to be.
            handle = tempfile.NamedTemporaryFile(
                dir=str(path.parent), suffix=".npz", delete=False
            )
            handle.close()
            np.savez_compressed(handle.name, **arrays)
            os.replace(handle.name, path)
            written += 1

        if index % 500 == 0:
            print(f"  {index}/{len(files)} examined, {written} rewritten, {already} already done")

    verb = "would rewrite" if args.dry_run else "rewrote"
    print(f"{verb} {written} archives, {already} already carried the keys, in {directory}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
