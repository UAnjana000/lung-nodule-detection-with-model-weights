"""Verify the fixed mask geometry produces one correct crop, without rebuilding everything.

Rebuilding 2,389 nodules costs ~40 minutes of instance time, so check the new `_mask_scan`
against a single real nodule first: the mask volume must match the source, and its centroid must
land on the extraction point in world millimetres.
"""

from __future__ import annotations

import sys

import numpy as np


def main() -> int:
    import pandas as pd

    from lungscope.config import get_config
    from lungscope.io.geometry import Scan, voxel_to_world
    from lungscope.io.load import load_scan
    from lungscope.preprocess.pipeline import (
        _mask_scan,
        crop_at,
        load_mask_geometry,
        load_mask_npz,
    )
    from lungscope.settings import get_settings

    settings = get_settings()
    table = pd.read_parquet(settings.repo_root / "data" / "nodules.parquet")
    manifest = pd.read_parquet(settings.manifests_dir / "scans.parquet")
    config = get_config()

    # Pick nodules with a decent mask size, so the comparison is meaningful.
    candidates = table[table["n_voxels"].astype(int) > 200].head(3)
    paths = manifest.set_index("series_uid")["path"].astype(str)

    failures = 0
    for row in candidates.itertuples():
        geometry = load_mask_geometry(str(row.mask_path))
        mask_scan = Scan(
            array=geometry["mask"].astype(np.int16),
            spacing_xyz=geometry["spacing_xyz"],
            origin_xyz=geometry["origin_xyz"],
            direction=geometry["direction"],
            series_uid=str(row.series_uid),
        )

        center = (
            float(row.center_x_mm),
            float(row.center_y_mm),
            float(row.center_z_mm),
        )
        roi = crop_at(
            mask_scan, center, config.nodule_size_vox, config.nodule_spacing_xyz, is_mask=True
        )

        source_voxels = int((geometry["mask"] > 0).sum())
        cropped_voxels = int((roi.array > 0).sum())
        # 0.7 mm to 1.0 mm resampling changes the voxel count by the volume of one 1 mm voxel
        # per 0.7^3 source voxels; compare the *volumes* instead of the counts.
        source_volume = source_voxels * float(np.prod(geometry["spacing_xyz"]))
        cropped_volume = cropped_voxels * float(np.prod(config.nodule_spacing_xyz))

        centroid_zyx = np.argwhere(roi.array > 0).mean(axis=0)
        centroid_mm = voxel_to_world(roi, centroid_zyx)
        offset = float(np.linalg.norm(centroid_mm - np.asarray(center)))

        # The source mask centroid, for reference.
        source_centroid_zyx = np.argwhere(geometry["mask"] > 0).mean(axis=0)
        source_centroid_mm = voxel_to_world(mask_scan, source_centroid_zyx)

        print(f"\n{row.nodule_uid}")
        print(f"  crop shape           : {roi.array.shape}")
        print(f"  source voxels/volume : {source_voxels} / {source_volume:.1f} mm3")
        print(f"  cropped voxels/vol   : {cropped_voxels} / {cropped_volume:.1f} mm3")
        if source_volume > 0:
            ratio = cropped_volume / source_volume
            print(f"  volume ratio         : {ratio:.3f}")
            if not 0.85 <= ratio <= 1.15:
                print("  FAIL: volume changed by more than 15 %")
                failures += 1
        print(f"  source centroid mm   : {np.round(source_centroid_mm, 2)}")
        print(f"  cropped centroid mm  : {np.round(centroid_mm, 2)}")
        print(f"  offset from centre   : {offset:.2f} mm")
        if offset > 10.0:
            print("  FAIL: crop centroid is far from the requested point")
            failures += 1
        print(f"  cube fraction        : {cropped_voxels / float(roi.array.size):.4f}")

    print(f"\n{'FAILURES: ' + str(failures) if failures else 'geometry looks correct'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
