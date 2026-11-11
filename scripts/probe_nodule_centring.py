"""Why is the cached nodule 46 mm off the centre of its own crop?

`crop_roi` takes a world point and returns a cube centred on it, so the mask centroid should be
within a couple of millimetres of the cube's middle. The remote gate measured a **46.5 mm**
median offset, which is far too large to be nodule shape. This prints the pieces separately --
the source mask centroid, the point we asked for, the crop origin, and where the mask landed --
so the wrong one is obvious rather than guessed at.
"""

from __future__ import annotations

import sys

import numpy as np


def main() -> int:
    from lungscope.config import get_config
    from lungscope.io.geometry import voxel_to_world, world_to_voxel
    from lungscope.preprocess.pipeline import load_mask_npz, load_nodule_cache

    import pandas as pd

    from lungscope.settings import get_settings

    settings = get_settings()
    table = pd.read_parquet(settings.repo_root / "data" / "nodules.parquet")
    config = get_config()
    directory = config.cache_dir("nodule")
    files = sorted(directory.glob("*.npz"))[:5]
    if not files:
        print("the nodule cache is empty")
        return 1

    rows = table.set_index(table["nodule_uid"].astype(str))
    for path in files:
        uid = path.stem
        payload = load_nodule_cache(uid)
        mask = np.asarray(payload["mask"]).astype(bool)
        if not mask.any():
            print(f"{uid}: EMPTY mask")
            continue

        # Where the mask landed inside the cache cube.
        cached_centroid = np.argwhere(mask).mean(axis=0)
        cube_mid = (np.asarray(mask.shape, dtype=np.float64) - 1) / 2.0
        offset = np.linalg.norm(cached_centroid - cube_mid)

        # Where the source mask's centroid is, in the source grid.
        row = rows.loc[uid]
        source_mask, source_affine, source_spacing = load_mask_npz(str(row["mask_path"]))
        source_centroid_zyx = np.argwhere(source_mask > 0).mean(axis=0)
        source_centroid_mm = (
            (source_affine[:3, :3] @ source_centroid_zyx) + source_affine[:3, 3]
        )

        wanted = np.asarray(
            [float(row["center_x_mm"]), float(row["center_y_mm"]), float(row["center_z_mm"])]
        )

        # Where the cached cube says its origin is, and where it claims the centre was.
        origin = np.asarray(payload["origin_xyz"], dtype=np.float64)
        direction = np.asarray(payload["direction"], dtype=np.float64)
        spacing = np.asarray(payload["spacing_xyz"], dtype=np.float64)
        # The cube's middle voxel in world mm, through the affine the cache recorded.
        mid_zyx = (np.asarray(mask.shape, dtype=np.float64) - 1) / 2.0
        affine = np.eye(4)
        affine[:3, :3] = direction @ np.diag(spacing[::-1] * np.array([1.0, 1.0, 1.0])) @ np.diag(
            [1.0, 1.0, 1.0]
        )
        # Simpler and unambiguous: rebuild from the recorded keys the same way geometry does.
        from lungscope.io.geometry import Roi

        roi = Roi(
            array=np.asarray(payload["image"]),
            spacing_xyz=tuple(float(v) for v in spacing),
            origin_xyz=tuple(float(v) for v in origin),
            direction=direction,
            center_zyx=tuple(float(v) for v in mid_zyx),
        )
        cube_mid_mm = voxel_to_world(roi, mid_zyx)
        cached_centroid_mm = voxel_to_world(roi, cached_centroid)

        print(f"\n{uid}")
        print(f"  table centre_xyz_mm     : {np.round(wanted, 2)}")
        print(f"  source mask centroid mm : {np.round(source_centroid_mm, 2)}")
        print(f"    |table - centroid|    : {np.linalg.norm(wanted - source_centroid_mm):.2f} mm")
        print(f"  cache cube middle mm    : {np.round(cube_mid_mm, 2)}")
        print(f"    |cube - table|        : {np.linalg.norm(cube_mid_mm - wanted):.2f} mm")
        print(f"  cached mask centroid mm : {np.round(cached_centroid_mm, 2)}")
        print(f"    |cached - table|      : {np.linalg.norm(cached_centroid_mm - wanted):.2f} mm")
        print(f"  voxel offset in cube    : {offset:.1f} voxels (1 mm each)")
        print(f"  mask voxel count        : {int(mask.sum())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
