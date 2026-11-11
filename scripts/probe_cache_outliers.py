"""Characterise every cached nodule that the step 06 gate would reject.

Three gate assertions can fail on real data, and they fail for different reasons:
  * an empty cached mask -- either a genuine data defect or a crop that missed;
  * a cached volume far from the source volume -- again either, or a resampling artefact;
  * a mask centroid far from the cube centre -- the marker point may be off the lesion.

Printing the source facts (mask voxels, mask extent in mm, distance from the requested point) next
to the cached facts distinguishes "our crop is wrong" from "the annotation is".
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
    config = get_config()
    directory = config.cache_dir("nodule")
    files = sorted(directory.glob("*.npz"))
    print(f"{len(files):,} cached nodules")

    rows = table.set_index(table["nodule_uid"].astype(str))
    empty, bad_volume, off_centre = [], [], []
    offsets = []
    ratios = []

    for path in files:
        uid = path.stem
        if uid not in rows.index:
            continue
        payload = load_nodule_cache(uid)
        mask = np.asarray(payload["mask"]).astype(bool)
        cube_mid = (np.asarray(mask.shape, dtype=np.float64) - 1) / 2.0

        if not mask.any():
            empty.append(uid)
            continue

        offset = float(np.linalg.norm(np.argwhere(mask).mean(axis=0) - cube_mid))
        offsets.append(offset)
        # The table's own volume, since these cubes predate the `source_volume_mm3` key.
        reference = float(rows.loc[uid, "volume_mm3"])
        cached = float(mask.sum()) * float(np.prod(payload["spacing_xyz"]))
        ratio = cached / reference if reference > 0 else float("nan")
        if np.isfinite(ratio):
            ratios.append(ratio)
        if np.isfinite(ratio) and not 0.90 <= ratio <= 1.10:
            bad_volume.append((uid, reference, cached, ratio))
        if offset > 32.0:
            off_centre.append((uid, offset))

    print(f"empty cached masks      : {len(empty)}")
    print(f"volume outside +-10%    : {len(bad_volume)}")
    print(f"centroid beyond 32 vox  : {len(off_centre)}")
    if offsets:
        arr = np.asarray(offsets)
        print(
            f"centroid offset voxels  : median {np.median(arr):.1f}, "
            f"p90 {np.percentile(arr, 90):.1f}, max {arr.max():.1f}"
        )
    if ratios:
        arr = np.asarray(ratios)
        print(
            f"volume ratio            : median {np.median(arr):.3f}, "
            f"p1 {np.percentile(arr, 1):.3f}, p99 {np.percentile(arr, 99):.3f}"
        )

    interesting = [uid for uid, _ in off_centre[:4]] + empty[:4] + [u for u, *_ in bad_volume[:4]]
    for uid in dict.fromkeys(interesting):
        row = rows.loc[uid]
        geometry = load_mask_geometry(str(row.mask_path))
        source = geometry["mask"] > 0
        label = ""
        payload = None
        try:
            payload = load_nodule_cache(uid)
        except FileNotFoundError:
            label = " (no cache)"

        print(f"\n{uid}{label}")
        print(f"  source mask voxels   : {int(source.sum())}")
        print(f"  source spacing_xyz   : {np.round(geometry['spacing_xyz'], 3)}")
        if source.any():
            zyx = np.argwhere(source)
            extent_mm = (zyx.max(axis=0) - zyx.min(axis=0) + 1) * np.asarray(
                geometry["spacing_xyz"]
            )[::-1]
            print(f"  source mask extent mm: {np.round(extent_mm, 1)} (x, y, z)")
            centroid = zyx.mean(axis=0)
            affine = np.eye(4)
            affine[:3, :3] = np.asarray(geometry["direction"]) @ np.diag(
                np.asarray(geometry["spacing_xyz"])[::-1]
            )
            affine[:3, 3] = geometry["origin_xyz"]
            centroid_xyz = affine[:3, :3] @ centroid + affine[:3, 3]
            requested = np.asarray(
                [float(row.center_x_mm), float(row.center_y_mm), float(row.center_z_mm)]
            )
            print(f"  source centroid xyz  : {np.round(centroid_xyz, 2)}")
            print(f"  requested centre xyz : {np.round(requested, 2)}")
            print(f"  |centroid - centre|  : {np.linalg.norm(centroid_xyz - requested):.2f} mm")
        print(f"  table diameter_mm    : {float(row.diameter_mm):.2f}")
        print(f"  table volume_mm3     : {float(row.volume_mm3):.2f}")
        if payload is not None:
            mask = np.asarray(payload["mask"]).astype(bool)
            cached = float(mask.sum()) * float(np.prod(payload["spacing_xyz"]))
            print(f"  cached voxels/volume : {int(mask.sum())} / {cached:.1f} mm3")
            if mask.any():
                cube_mid = (np.asarray(mask.shape, dtype=np.float64) - 1) / 2.0
                print(
                    "  cached centroid offset: "
                    f"{np.linalg.norm(np.argwhere(mask).mean(axis=0) - cube_mid):.1f} voxels"
                )
    return 0


if __name__ == "__main__":
    sys.exit(main())
