"""Compare three ways to put a hard mask on a new grid.

  nearest        - point sampling (what the cache does now)
  threshold 0.5  - linear interpolation of the binary field, then >= 0.5. Linear interpolation
                   of a 0/1 field is the voxel's *coverage fraction*, so thresholding at a half
                   is an area-weighted majority vote: unbiased, and it keeps the output binary.
  best           - whichever of the two is closer, to see how much headroom is available.

This is cheap (no upsampling), unlike the 4x grid probe, so it can run over hundreds of nodules.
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
    picked = table.iloc[rng.choice(len(table), size=min(400, len(table)), replace=False)]

    nearest_err, threshold_err = [], []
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
        reference = float(row.volume_mm3)
        if reference <= 0:
            continue
        voxel = float(np.prod(spacing))

        point = crop_roi(scan, center, size, spacing, pad_hu=0.0, is_mask=True)
        # The same crop with linear interpolation: `is_mask=False` gives order=1, and the
        # pad value must be 0 so the outside does not bias the threshold.
        linear = crop_roi(scan, center, size, spacing, pad_hu=0.0, is_mask=False)
        coverage = np.asarray(linear.array, dtype=np.float32)

        nearest_voxels = int((np.asarray(point.array) > 0).sum())
        threshold_voxels = int((coverage >= 0.5).sum())
        nearest_err.append(abs(nearest_voxels * voxel - reference) / reference)
        threshold_err.append(abs(threshold_voxels * voxel - reference) / reference)

    nearest_err = np.asarray(nearest_err)
    threshold_err = np.asarray(threshold_err)
    print(f"nodules compared: {len(nearest_err)}\n")
    for name, series in (
        ("nearest", nearest_err),
        ("linear + >=0.5", threshold_err),
    ):
        print(
            f"{name:<15} median {np.median(series):>6.3f}  p75 {np.quantile(series, 0.75):>6.3f}"
            f"  p90 {np.quantile(series, 0.90):>6.3f}  max {series.max():>6.3f}"
            f"  over 10%: {int((series > 0.10).sum())}"
        )
    better = int((threshold_err < nearest_err).sum())
    print(f"\nlinear+threshold is closer on {better} of {len(nearest_err)} nodules")
    print(f"mean error: nearest {nearest_err.mean():.3f}, linear {threshold_err.mean():.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
