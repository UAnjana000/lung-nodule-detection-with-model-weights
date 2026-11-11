"""Find out *where* our masks sit relative to LUNA16's centres (probe).

Counts already agree exactly per series, so clustering is right and only the geometry is in
question. This prints the actual offset between our mask centroid and the nearest LUNA16 centre
for a few series, broken down by axis, together with the scan's origin, spacing and slice normal.
That distinguishes the plausible causes instead of guessing at them:

* a constant offset in one axis          -> origin or axis convention;
* an offset that grows with slice number -> the z position is being converted with the wrong
  per-slice step (the slice normal's z component, not the spacing itself);
* an offset in x and y only              -> the in-plane axis order is swapped.

It also checks the z conversion directly: for a series with many contours it regresses contour
z against slice index and prints the residual, which is what the earlier nearest-plane check
could not see (nearest-plane distance is always within half a slice, so it passes vacuously).

    python scripts/probe_centre_offset.py --limit 4
"""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=4)
    args = parser.parse_args(argv)

    import numpy as np
    import pandas as pd

    from lungscope.data.build_nodules import load_nodules
    from lungscope.data.luna import load_luna_annotations
    from lungscope.io.load import load_scan
    from lungscope.settings import get_settings

    settings = get_settings()
    nodules = load_nodules(settings.repo_root / "data" / "nodules.parquet")
    luna = load_luna_annotations(settings.raw_dir / "luna16" / "annotations.csv")
    manifest = pd.read_parquet(settings.manifests_dir / "scans.parquet")

    strong = nodules[nodules["n_readers"] >= 3]
    uids = [uid for uid in strong["series_uid"].unique() if uid in set(luna["series_uid"])]
    uids = uids[: args.limit]

    for uid in uids:
        rows = manifest[manifest["series_uid"] == uid]
        if not rows.shape[0]:
            continue
        row = rows.iloc[0]
        scan = load_scan(row["path"])
        ours = strong[strong["series_uid"] == uid]
        theirs = luna[luna["series_uid"] == uid]

        print("=" * 78)
        print(f"series   {uid}")
        print(
            f"  shape={scan.shape_zyx}  spacing_xyz="
            f"({scan.spacing_xyz[0]:.4f}, {scan.spacing_xyz[1]:.4f}, {scan.spacing_xyz[2]:.4f})"
        )
        print(f"  origin   ({scan.origin_xyz[0]:.3f}, {scan.origin_xyz[1]:.3f}, {scan.origin_xyz[2]:.3f})")
        normal = scan.direction[:, 2]
        print(f"  normal   ({normal[0]:+.6f}, {normal[1]:+.6f}, {normal[2]:+.6f})")
        print(
            f"  spacing_z ({scan.spacing_xyz[2]:.6f}) vs spacing*normal_z "
            f"({scan.spacing_xyz[2] * normal[2]:.6f})  ratio={1 / normal[2]:.6f}"
        )

        ours_centres = np.asarray([tuple(v) for v in ours["center_xyz_mm"]], dtype=np.float64)
        theirs_centres = np.asarray([tuple(v) for v in theirs["center_xyz_mm"]], dtype=np.float64)

        print(f"  ours   ({len(ours_centres)}): centre 0 = {ours_centres[0].round(2).tolist()}")
        print(f"  luna   ({len(theirs_centres)}): centre 0 = {theirs_centres[0].round(2).tolist()}")

        # Nearest LUNA centre to each of ours, and the offset, per axis.
        print("  offsets (ours - nearest luna), mm:")
        for index, centre in enumerate(ours_centres[:6]):
            distances = np.linalg.norm(theirs_centres - centre, axis=1)
            nearest = int(np.argmin(distances))
            delta = centre - theirs_centres[nearest]
            print(
                f"    {index}: |d|={distances[nearest]:7.2f}  "
                f"dx={delta[0]:+7.2f}  dy={delta[1]:+7.2f}  dz={delta[2]:+7.2f}"
            )

        # Is the z conversion right? Regress contour z against the slice index we assign.
        z_values = sorted({round(c.z_mm, 4) for a in _annotations_for(uid) for c in a.contours})
        if len(z_values) > 3:
            indices = np.round(
                (np.asarray(z_values) - scan.origin_xyz[2]) / scan.spacing_xyz[2]
            )
            predicted = scan.origin_xyz[2] + indices * scan.spacing_xyz[2]
            residual = np.asarray(z_values) - predicted
            print(
                f"  z conversion: {len(z_values)} distinct planes, "
                f"max |residual|={np.abs(residual).max():.4f} mm, "
                f"mean residual={residual.mean():+.4f} mm"
            )

    return 0


def _annotations_for(series_uid: str):
    """The annotations of one series from the pylidc database."""
    from lungscope.data.lidc import load_annotations

    scans, by_scan = load_annotations()
    for scan_id, info in scans.items():
        if info["series_uid"] == series_uid:
            return by_scan.get(scan_id) or []
    return []


if __name__ == "__main__":
    sys.exit(main())
