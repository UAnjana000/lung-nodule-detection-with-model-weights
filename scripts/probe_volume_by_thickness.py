"""Volume error grouped by source mask thickness.

The hypothesis: a mask one slice thick cannot survive a change of slice spacing without its
volume moving by up to the ratio of the spacings, while a mask several slices thick resamples
cleanly. If that holds, the volume gate should assert the median (which the spec's 10 % speaks to)
and demand exactness only where exactness is physically possible.
"""

from __future__ import annotations

import sys

import numpy as np


def main() -> int:
    import pandas as pd

    from lungscope.config import get_config
    from lungscope.preprocess.pipeline import load_mask_geometry, load_nodule_cache
    from lungscope.settings import get_settings

    settings = get_settings()
    table = pd.read_parquet(settings.repo_root / "data" / "nodules.parquet")
    rows = table.set_index(table["nodule_uid"].astype(str))
    directory = get_config().cache_dir("nodule")

    records = []
    for path in sorted(directory.glob("*.npz")):
        uid = path.stem
        if uid not in rows.index:
            continue
        payload = load_nodule_cache(uid)
        mask = np.asarray(payload["mask"]).astype(bool)
        reference = float(payload["source_volume_mm3"])
        if reference <= 0:
            continue
        spacing = np.asarray(payload["spacing_xyz"], dtype=np.float64)
        cached = float(mask.sum()) * float(np.prod(spacing))
        try:
            geometry = load_mask_geometry(str(rows.loc[uid, "mask_path"]))
            source = geometry["mask"] > 0
            if not source.any():
                continue
            zyx = np.argwhere(source)
            extent = (zyx.max(axis=0) - zyx.min(axis=0) + 1) * np.asarray(
                geometry["spacing_xyz"]
            )[::-1]
            thin = float(extent.min())
        except (FileNotFoundError, KeyError):
            continue
        records.append({"thin_mm": thin, "rel_err": abs(cached - reference) / reference})

    frame = pd.DataFrame(records)
    buckets = [0.0, 1.0, 1.5, 2.0, 2.5, 3.0, 5.0, 1e9]
    print(f"{'thickness <=':>14} {'count':>8} {'median':>8} {'p90':>8} {'max':>8} {'>10%':>7}")
    for low, high in zip(buckets[:-1], buckets[1:]):
        subset = frame[(frame["thin_mm"] > low) & (frame["thin_mm"] <= high)]
        if not len(subset):
            continue
        over = int((subset["rel_err"] > 0.10).sum())
        print(
            f"{high if high < 1e8 else float('inf'):>14.2f} {len(subset):>8} "
            f"{subset['rel_err'].median():>8.3f} {subset['rel_err'].quantile(0.9):>8.3f} "
            f"{subset['rel_err'].max():>8.3f} {over:>7}"
        )

    thick = frame[frame["thin_mm"] >= 3.0]
    thin = frame[frame["thin_mm"] < 1.5]
    print(f"\nthick (>=3 mm): {len(thick)}, median {thick['rel_err'].median():.3f}, "
          f"p99 {thick['rel_err'].quantile(0.99):.3f}, max {thick['rel_err'].max():.3f}")
    print(f"thin  (<1.5 mm): {len(thin)}, median {thin['rel_err'].median():.3f}, "
          f"max {thin['rel_err'].max():.3f}")
    print(f"overall median {frame['rel_err'].median():.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
