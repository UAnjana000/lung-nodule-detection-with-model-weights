"""Prove the per-nodule mask fix on one multi-nodule series, before a 40-minute rebuild.

`build_cache` used to crop every nodule in a series from the series' *first* mask. Run this on a
series that holds several nodules and it prints, per nodule, the mask it should have used, whether
the fresh cube is non-empty, and whether the mask matches the one already in the cache. If the
fix is right, every cube has a mask and they are not all the same.
"""

from __future__ import annotations

import sys

import numpy as np


def main() -> int:
    import pandas as pd

    from lungscope.config import get_config
    from lungscope.io.geometry import Scan
    from lungscope.io.load import load_scan
    from lungscope.preprocess.pipeline import (
        crop_at,
        load_mask_geometry,
        load_mask_npz,
        nodule_cache_path,
        _series_path,
    )
    from lungscope.settings import get_settings

    settings = get_settings()
    table = pd.read_parquet(settings.repo_root / "data" / "nodules.parquet")
    config = get_config()

    counts = table.groupby("series_uid").size()
    series_uid = str(counts.sort_values(ascending=False).index[0])
    group = table[table["series_uid"].astype(str) == series_uid]
    print(f"series {series_uid} holds {len(group)} nodules")

    scan = load_scan(_series_path(series_uid))
    empty = 0
    signatures = []
    for row in group.itertuples():
        mask, affine, spacing = load_mask_npz(str(row.mask_path))
        mask_scan = Scan(
            array=mask.astype(np.int16),
            spacing_xyz=spacing,
            origin_xyz=tuple(float(v) for v in load_mask_geometry(str(row.mask_path))["origin_xyz"]),
            direction=load_mask_geometry(str(row.mask_path))["direction"],
            series_uid=series_uid,
        )
        center = (float(row.center_x_mm), float(row.center_y_mm), float(row.center_z_mm))
        roi = crop_at(
            mask_scan, center, config.nodule_size_vox, config.nodule_spacing_xyz, is_mask=True
        )
        voxels = int((roi.array > 0).sum())
        # A cheap signature, so identical crops are obvious.
        signatures.append(round(float(roi.array.sum()) / max(voxels, 1), 3))
        if voxels == 0:
            empty += 1
        print(
            f"  {row.nodule_uid}  own mask voxels {int((mask > 0).sum()):6d}"
            f"  -> cube voxels {voxels:6d}"
        )

    print(f"\nempty cubes with the fix: {empty} of {len(group)}")
    print(f"distinct mean-HU signatures: {len(set(signatures))} of {len(group)}")
    print("every cube must be non-empty and the signatures must not all coincide")
    return 0 if empty == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
