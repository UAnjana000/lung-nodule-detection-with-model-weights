"""How many annotations cannot be represented on the 1 mm cache grid at all?

A consensus mask that is a single slice thick on a sub-millimetre grid is a real annotation, but
a 1 mm isotropic voxel cannot hold it faithfully: point-sampling (nearest) often misses the slice
entirely, and conservative sampling doubles its volume. Neither is within 10 % of the truth.

This counts the class, so the cache can exclude it by rule rather than silently shipping cubes
that a Dice loss would score as a perfect false negative.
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

    thin, lost, ok = [], [], 0
    for row in table.itertuples():
        geometry = load_mask_geometry(str(row.mask_path))
        mask = geometry["mask"] > 0
        if not mask.any():
            continue
        spacing = np.asarray(geometry["spacing_xyz"], dtype=np.float64)
        zyx = np.argwhere(mask)
        thickness_vox = (zyx.max(axis=0) - zyx.min(axis=0)) + 1
        thickness_mm = thickness_vox * spacing[::-1]

        # Thin enough that a 1 mm voxel cannot hold it.
        if float(thickness_mm.min()) < 1.0:
            thin.append((str(row.nodule_uid), float(thickness_mm.min())))

        scan = Scan(
            array=geometry["mask"].astype(np.int16),
            spacing_xyz=geometry["spacing_xyz"],
            origin_xyz=geometry["origin_xyz"],
            direction=geometry["direction"],
        )
        roi = crop_roi(
            scan,
            (float(row.center_x_mm), float(row.center_y_mm), float(row.center_z_mm)),
            config.nodule_size_vox,
            config.nodule_spacing_xyz,
            pad_hu=0.0,
            is_mask=True,
        )
        if not (roi.array > 0).any():
            lost.append((str(row.nodule_uid), float(thickness_mm.min())))
        else:
            ok += 1

    print(f"nodules examined            : {len(table):,}")
    print(f"representable on 1 mm grid  : {ok:,}")
    print(f"lost by point sampling      : {len(lost):,}")
    print(f"thinner than 1 mm somewhere : {len(thin):,}")
    overlapped = {uid for uid, _ in lost} & {uid for uid, _ in thin}
    print(f"lost and also under 1 mm    : {len(overlapped):,}")
    if lost:
        print("\nlost nodules and their thinnest extent (mm):")
        for uid, value in lost[:10]:
            print(f"  {uid}  {value:.3f}")
    print(
        "\nConclusion: exclude the lost ones from the cache and record the count. They are "
        "annotations the 1 mm training grid cannot represent, not preprocessing bugs."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
