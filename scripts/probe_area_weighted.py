"""Does area-weighted (majority-vote) resampling preserve mask volume better than point sampling?

Point sampling (nearest) decides each output voxel from a single source point, so a boundary
moves by up to half a voxel in an essentially arbitrary direction. Area-weighted resampling asks
"is the majority of this output voxel inside the mask?", which is the standard partial-volume
rule for binary fields and is unbiased: a voxel is added exactly when the mask covers more than
half of it.

Both keep the output hard and binary, so a Dice loss sees the same kind of target either way. The
question is only which one stays closer to the source volume.
"""

from __future__ import annotations

import sys

import numpy as np


def main() -> int:
    import pandas as pd

    from lungscope.config import get_config
    from lungscope.io.geometry import Scan, crop_roi
    from lungscope.preprocess.pipeline import load_mask_geometry
    from lungscope.settings import get_settings

    settings = get_settings()
    table = pd.read_parquet(settings.repo_root / "data" / "nodules.parquet")
    config = get_config()

    rng = np.random.default_rng(5)
    picked = table.iloc[rng.choice(len(table), size=min(250, len(table)), replace=False)]

    point_err, area_err, signed = [], [], []
    for row in picked.itertuples():
        try:
            geometry = load_mask_geometry(str(row.mask_path))
        except (FileNotFoundError, KeyError):
            continue
        if not bool((geometry["mask"] > 0).any()):
            continue
        scan = Scan(
            array=geometry["mask"].astype(np.int16),
            spacing_xyz=geometry["spacing_xyz"],
            origin_xyz=geometry["origin_xyz"],
            direction=geometry["direction"],
        )
        center = (float(row.center_x_mm), float(row.center_y_mm), float(row.center_z_mm))
        size = config.nodule_size_vox
        spacing = config.nodule_spacing_xyz

        point = crop_roi(scan, center, size, spacing, pad_hu=0.0, is_mask=True)
        reference = float(row.volume_mm3)
        if reference <= 0:
            continue

        # Area-weighted: the mask resampled on a 4x finer grid, averaged back down, thresholded
        # at one half. Upsampling first makes each output voxel's coverage measurable.
        factor = 4
        fine = crop_roi(
            scan,
            center,
            size * factor,
            tuple(v / factor for v in spacing),
            pad_hu=0.0,
            is_mask=True,
        )
        fine_mask = (np.asarray(fine.array) > 0).astype(np.float32)
        coverage = fine_mask.reshape(
            size, factor, size, factor, size, factor
        ).mean(axis=(1, 3, 5))
        area_voxels = int((coverage >= 0.5).sum())

        point_voxels = int((np.asarray(point.array) > 0).sum())
        voxel_volume = float(np.prod(spacing))
        point_volume = point_voxels * voxel_volume
        area_volume = area_voxels * voxel_volume

        point_err.append(abs(point_volume - reference) / reference)
        area_err.append(abs(area_volume - reference) / reference)
        signed.append((area_volume - reference) / reference)

    point_err = np.asarray(point_err)
    area_err = np.asarray(area_err)
    signed = np.asarray(signed)
    print(f"nodules compared      : {len(point_err)}")
    for name, series in (("point (nearest)", point_err), ("area-weighted", area_err)):
        print(
            f"{name:<18} median {series.mean():>0.0f}% | median "
            f"{np.median(series):.3f} | p90 {np.quantile(series, 0.9):.3f} | "
            f"max {series.max():.3f} | over 10%: {int((series > 0.10).sum())}"
        )
    print(f"\narea-weighted signed bias: mean {signed.mean():+.3f} (0 = unbiased)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
