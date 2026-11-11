"""Does nearest-neighbour resampling rescue the thin masks, and does it change the others?

Before rebuilding 2,389 cubes again, measure what the interpolation change actually does to the
two known-empty nodules and to a random sample of ordinary ones. Nearest-neighbour should give
the thin ones a non-empty mask, and should not move the ordinary ones far: a mask is binary, so
the resampled result differs only along the boundary.
"""

from __future__ import annotations

import sys

import numpy as np

THIN = [
    "1.3.6.1.4.1.14519.5.2.1.6279.6001.116703382344406837243058680403_5078",
    "1.3.6.1.4.1.14519.5.2.1.6279.6001.394470743585708729682444806008_3231",
]


def main() -> int:
    import pandas as pd

    from lungscope.config import get_config
    from lungscope.io.geometry import Scan, crop_roi
    from lungscope.preprocess.pipeline import crop_at, load_mask_geometry
    from lungscope.settings import get_settings

    settings = get_settings()
    table = pd.read_parquet(settings.repo_root / "data" / "nodules.parquet")
    config = get_config()
    rows = table.set_index(table["nodule_uid"].astype(str))

    rng = np.random.default_rng(3)
    ordinary = [
        str(uid) for uid in rng.choice(table["nodule_uid"].astype(str).to_numpy(), 12, replace=False)
    ]

    print(f"{'nodule':<28} {'source':>7} {'linear':>7} {'nearest':>7} {'vol ratio':>10}")
    failures = 0
    for uid in THIN + ordinary:
        if uid not in rows.index:
            continue
        row = rows.loc[uid]
        geometry = load_mask_geometry(str(row["mask_path"]))
        mask_scan = Scan(
            array=geometry["mask"].astype(np.int16),
            spacing_xyz=geometry["spacing_xyz"],
            origin_xyz=geometry["origin_xyz"],
            direction=geometry["direction"],
        )
        center = (float(row["center_x_mm"]), float(row["center_y_mm"]), float(row["center_z_mm"]))
        size = config.nodule_size_vox
        spacing = config.nodule_spacing_xyz

        linear = crop_roi(
            mask_scan, center, size, spacing, pad_hu=0.0, is_mask=False
        )
        nearest = crop_at(mask_scan, center, size, spacing, is_mask=True)

        source_voxels = int((geometry["mask"] > 0).sum())
        linear_voxels = int((linear.array > 0).sum())
        nearest_voxels = int((nearest.array > 0).sum())
        reference = float(row["volume_mm3"])
        cached_volume = nearest_voxels * float(np.prod(spacing))
        ratio = cached_volume / reference if reference > 0 else float("nan")

        flag = ""
        if nearest_voxels == 0:
            flag = "  <- STILL EMPTY"
            failures += 1
        elif not 0.9 <= ratio <= 1.1:
            flag = "  <- volume off"
            failures += 1
        print(
            f"{uid[-28:]:<28} {source_voxels:>7} {linear_voxels:>7} {nearest_voxels:>7}"
            f" {ratio:>10.3f}{flag}"
        )
    print(f"\n{'problems: ' + str(failures) if failures else 'nearest-neighbour is correct'}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
