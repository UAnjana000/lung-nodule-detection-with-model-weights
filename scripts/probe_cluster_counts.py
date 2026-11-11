"""Compare our nodule clustering with pylidc's own, and print the distributions (probe).

Two questions, both about whether the numbers are *right* rather than merely produced:

1. **Are clusters being missed or merged?** pylidc groups annotations itself through
   ``scan.cluster_annotations()``, which is database work and does not touch the numpy-2-broken
   mask helpers. Comparing its count with ours per scan is a free independent check -- exactly
   what catches an overlap rule that is too strict (readers who barely touch) or too loose.
2. **Do the distributions look like LIDC?** Mostly solid, mostly non-calcified, median diameter
   a few millimetres.

    python scripts/probe_cluster_counts.py [--table PATH] [--limit 30]
"""

from __future__ import annotations

import argparse
import warnings
from collections import Counter

import numpy as np


def main() -> int:
    warnings.filterwarnings("ignore")

    import pylidc as pl

    from lungscope.data.build_nodules import load_nodules
    from lungscope.data.lidc import SliceGrid, cluster_nodules, load_annotations

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", default="/home/lungscope/tmp_nodules.parquet")
    parser.add_argument("--limit", type=int, default=30)
    args = parser.parse_args()

    frame = load_nodules(args.table)
    print("== our table ==")
    print(f"  scans: {frame['series_uid'].nunique()}  nodules: {len(frame)}")
    if len(frame):
        print(f"  readers per nodule: {dict(sorted(Counter(frame['n_readers']).items()))}")
        print(f"  solidity:  {dict(Counter(frame['solidity'].fillna('<missing>')))}")
        print(f"  calcified: {dict(Counter(frame['calcification'].fillna('<missing>')))}")
        print(
            f"  diameter mm: median {np.median(frame['diameter_mm']):.2f}  "
            f"min {frame['diameter_mm'].min():.2f}  max {frame['diameter_mm'].max():.2f}"
        )

    print()
    print("== pylidc's clustering vs ours ==")
    scans, by_scan = load_annotations()
    uid_to_scan_id = {info["series_uid"]: scan_id for scan_id, info in scans.items()}

    compared = agreed = 0
    details = []
    for series_uid, scan_id in list(uid_to_scan_id.items())[: args.limit]:
        annotations = by_scan.get(scan_id) or []
        if not annotations:
            continue
        scan = pl.query(pl.Scan).filter(pl.Scan.series_instance_uid == series_uid).first()
        if scan is None:
            continue
        try:
            theirs = scan.cluster_annotations()
        except Exception as exc:  # noqa: BLE001 - pylidc may raise on this numpy
            print(f"  pylidc clustering raised: {type(exc).__name__}: {exc}")
            return 1

        grid, shape = _grid_from_positions(annotations)
        if grid is None:
            continue
        ours = cluster_nodules(
            {"scan_id": scan_id, "patient_id": scan.patient_id, "series_uid": series_uid},
            annotations,
            shape_zyx=shape,
            grid=grid,
        )
        compared += 1
        if len(theirs) == len(ours):
            agreed += 1
        else:
            details.append((scan.patient_id, len(theirs), len(ours), len(annotations)))

    print(f"  scans compared:     {compared}")
    print(f"  same cluster count: {agreed}")
    print(f"  different:          {compared - agreed}")
    for patient, theirs, ours, annotations in details[:12]:
        print(f"    {patient}: pylidc {theirs}, ours {ours}, annotations {annotations}")
    return 0


def _grid_from_positions(annotations):
    """A grid whose planes are exactly the annotation z positions.

    Clustering only needs contours that share a plane to land on the same index. Deriving the
    grid from the stored positions rather than from a DICOM header keeps this comparison
    independent of the reader, which is the point: it isolates the *grouping* rule.
    """
    zs = sorted({round(c.z_mm, 4) for a in annotations for c in a.contours if c.inclusion})
    if not zs:
        return None, None
    steps = [b - a for a, b in zip(zs[:-1], zs[1:], strict=True) if b > a]
    # LIDC series are uniformly sampled, so the smallest gap is the slice spacing and every
    # stored z lands on a plane. If that ever fails, ``check_overlap`` in cluster_nodules says so.
    spacing = max(min(steps), 1e-3) if steps else 1.0
    return SliceGrid(origin_z=zs[0], spacing_z=spacing, n_slices=600), (600, 512, 512)


if __name__ == "__main__":
    raise SystemExit(main())
