"""Why do exactly two cached nodules still have an empty mask?

2 of 2,389 is not a systematic crop error any more. Two plausible causes remain, and they imply
different responses:

  * the marker point lies outside the lesion (a 128 mm cube should still catch it, so unlikely);
  * the mask is a handful of voxels on a 2.5 mm-slice scan, so resampling to 1 mm can drop them
    all -- nearest-neighbour keeps at least one voxel per surviving source voxel, so this needs
    checking rather than assuming.

Prints the source mask's voxel count, extent, and its distance from the requested centre.
"""

from __future__ import annotations

import sys

import numpy as np

NODULES = [
    "1.3.6.1.4.1.14519.5.2.1.6279.6001.116703382344406837243058680403_5078",
    "1.3.6.1.4.1.14519.5.2.1.6279.6001.394470743585708729682444806008_3231",
]


def main() -> int:
    import pandas as pd

    from lungscope.preprocess.pipeline import load_mask_geometry, load_nodule_cache
    from lungscope.settings import get_settings

    settings = get_settings()
    table = pd.read_parquet(settings.repo_root / "data" / "nodules.parquet")
    rows = table.set_index(table["nodule_uid"].astype(str))

    for uid in NODULES:
        if uid not in rows.index:
            print(f"{uid}: not in the table")
            continue
        row = rows.loc[uid]
        geometry = load_mask_geometry(str(row["mask_path"]))
        mask = geometry["mask"] > 0
        spacing = np.asarray(geometry["spacing_xyz"], dtype=np.float64)
        print(f"\n{uid}")
        print(f"  source mask voxels : {int(mask.sum())}")
        print(f"  source spacing_xyz : {np.round(spacing, 4)}")
        print(f"  table diameter_mm  : {float(row['diameter_mm']):.2f}")
        print(f"  table volume_mm3   : {float(row['volume_mm3']):.2f}")
        if mask.any():
            zyx = np.argwhere(mask)
            extent_vox = zyx.max(axis=0) - zyx.min(axis=0) + 1
            extent_mm = extent_vox * spacing[::-1]
            print(f"  extent (vox, zyx)  : {extent_vox}")
            print(f"  extent (mm, xyz)   : {np.round(extent_mm, 2)}")
            affine = np.eye(4)
            affine[:3, :3] = np.asarray(geometry["direction"]) @ np.diag(spacing[::-1])
            affine[:3, 3] = geometry["origin_xyz"]
            centroid = affine[:3, :3] @ zyx.mean(axis=0) + affine[:3, 3]
            requested = np.asarray(
                [float(row["center_x_mm"]), float(row["center_y_mm"]), float(row["center_z_mm"])]
            )
            print(f"  centroid xyz mm    : {np.round(centroid, 2)}")
            print(f"  requested xyz mm   : {np.round(requested, 2)}")
            print(f"  distance mm        : {np.linalg.norm(centroid - requested):.2f}")
        payload = load_nodule_cache(uid)
        cached = np.asarray(payload["mask"])
        print(f"  cached cube voxels : {int((cached > 0).sum())}")
        print(f"  cached keys        : {sorted(payload.files)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
