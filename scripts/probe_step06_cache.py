"""Step 06 diagnostic: why did every nodule cache row get skipped?

The first `build_cache` run wrote nothing and reported "1976 skipped for a missing scan or
mask". That number is exactly the train nodule count, so the failure is uniform and therefore
structural -- a path or a dtype, not a handful of bad series. This prints the three things that
can cause it, one per candidate cause.
"""

from __future__ import annotations

import sys
from pathlib import Path


def main() -> int:
    import pandas as pd

    from lungscope.settings import get_settings

    settings = get_settings()
    table = pd.read_parquet(settings.repo_root / "data" / "nodules.parquet")
    manifest = pd.read_parquet(settings.manifests_dir / "scans.parquet")

    print(f"nodules          : {len(table):,}")
    print(f"manifest scans   : {len(manifest):,}")
    print()

    print("== 1. mask paths ==")
    first = str(table["mask_path"].iloc[0])
    print(f"sample           : {first}")
    print(f"exists           : {Path(first).is_file()}")
    mask_dir = settings.data_dir / "processed" / "masks"
    print(f"mask dir         : {mask_dir} (is_dir={mask_dir.is_dir()})")
    if mask_dir.is_dir():
        print(f"files in dir     : {len(list(mask_dir.glob('*.npz'))):,}")
    print()

    print("== 2. scan_id types ==")
    if "scan_id" in manifest:
        print(f"manifest scan_id : {manifest['scan_id'].dtype}")
    else:
        print(f"manifest scan_id : ABSENT; columns are {list(manifest.columns)}")
    print(f"nodule   scan_id  : {table['scan_id'].dtype}")
    print(f"nodule   scan_ids : {sorted(table['scan_id'].astype('int64').unique())[:5]} ...")
    if "scan_id" in manifest:
        print(f"manifest scan_ids : {sorted(manifest['scan_id'].astype('int64').unique())[:5]} ...")
        overlap = set(table["scan_id"].astype("int64")) & set(manifest["scan_id"].astype("int64"))
        print(f"overlap           : {len(overlap):,}")
    print()

    print("== 3. series paths ==")
    sample_path = str(manifest["path"].iloc[0])
    print(f"sample           : {sample_path}")
    print(f"exists (dir)     : {Path(sample_path).is_dir()}")
    print(f"exists (file)    : {Path(sample_path).is_file()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
