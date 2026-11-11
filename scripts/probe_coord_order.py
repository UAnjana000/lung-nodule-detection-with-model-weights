"""Decide the in-plane order of the stored LIDC contour coordinates (probe).

The `coords` column holds pairs. Whether they are ``(row, col)`` or ``(x, y)`` -- which is
``(col, row)`` -- cannot be settled by reading whichever code wrote them, and getting it wrong
mirrors every mask diagonally. So it is decided from the data:

Each contour's centroid is converted to millimetres under both interpretations, and the distance
to the nearest LUNA16 centre of the same series is measured. The interpretation with the smaller
distance is the right one, and the gap between them shows how conclusive the answer is.

    python scripts/probe_coord_order.py --limit 6
"""

from __future__ import annotations

import argparse
import sqlite3
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=6)
    args = parser.parse_args(argv)

    import numpy as np
    import pandas as pd

    from lungscope.data.lidc import default_database
    from lungscope.data.luna import load_luna_annotations
    from lungscope.io.load import load_scan
    from lungscope.settings import get_settings

    settings = get_settings()
    luna = load_luna_annotations(settings.raw_dir / "luna16" / "annotations.csv")
    manifest = pd.read_parquet(settings.manifests_dir / "scans.parquet")

    connection = sqlite3.connect(f"file:{default_database()}?mode=ro", uri=True)
    try:
        series_uids = {
            series: scan_id
            for scan_id, series in connection.execute("select id, series_instance_uid from scans")
        }
        contour_rows = connection.execute(
            "select annotation_id, image_z_position, coalesce(coords, '') from contours"
        ).fetchall()
    finally:
        connection.close()

    by_scan: dict[int, list] = {}
    for annotation_id, z_mm, coords in contour_rows:
        points = _pairs(coords)
        if len(points):
            by_scan.setdefault(int(annotation_id), []).append((float(z_mm), points))
    annotation_to_scan = _annotation_to_scan()

    readable = manifest[manifest["readable"].fillna(False).astype(bool)]
    luna_uids = set(luna["series_uid"])
    chosen = [
        row
        for row in readable.itertuples()
        if str(row.series_uid) in luna_uids and str(row.series_uid) in series_uids
    ][: args.limit]

    as_is: list[float] = []
    swapped: list[float] = []
    for row in chosen:
        series_uid = str(row.series_uid)
        scan = load_scan(row.path)
        theirs = np.asarray(
            [tuple(v) for v in luna[luna["series_uid"] == series_uid]["center_xyz_mm"]],
            dtype=np.float64,
        )
        sx, sy, sz = scan.spacing_xyz
        ox, oy, oz = scan.origin_xyz
        n_y, n_x = scan.shape_zyx[1], scan.shape_zyx[2]

        scan_id = series_uids[series_uid]
        annotation_ids = [
            annotation_id
            for annotation_id, owner in annotation_to_scan.items()
            if owner == scan_id and annotation_id in by_scan
        ]
        for annotation_id in annotation_ids:
            for z_mm, points in by_scan[annotation_id]:
                k = int(round((z_mm - oz) / sz))
                for label, (px, py) in (
                    ("as_is", (points[:, 1].mean(), points[:, 0].mean())),
                    ("swapped", (points[:, 0].mean(), points[:, 1].mean())),
                ):
                    if not (0 <= px < n_x and 0 <= py < n_y):
                        continue
                    world = np.array([ox + px * sx, oy + py * sy, oz + k * sz])
                    distance = float(np.min(np.linalg.norm(theirs - world, axis=1)))
                    (as_is if label == "as_is" else swapped).append(distance)

    print(f"series checked    : {len(chosen)}")
    if as_is:
        arr = np.asarray(as_is)
        print(
            f"pairs as (row,col): n={len(arr):>5} mean {arr.mean():8.2f} mm "
            f"median {np.median(arr):6.2f} mm"
        )
    if swapped:
        arr = np.asarray(swapped)
        print(
            f"pairs as (col,row): n={len(arr):>5} mean {arr.mean():8.2f} mm "
            f"median {np.median(arr):6.2f} mm"
        )
    if as_is and swapped:
        as_is_median = float(np.median(np.asarray(as_is)))
        swapped_median = float(np.median(np.asarray(swapped)))
        verdict = "(row, col)" if as_is_median < swapped_median else "(col, row)"
        print(f"\nverdict: the stored pairs are {verdict}")
    return 0


def _pairs(text: str):
    """Parse ``"364,172\\n365,171"`` into an ``(N, 2)`` float array, order preserved."""
    import numpy as np

    rows = []
    for line in (text or "").strip().splitlines():
        parts = line.strip().split(",")
        if len(parts) == 2:
            rows.append((float(parts[0]), float(parts[1])))
    return np.asarray(rows, dtype=np.float64).reshape(-1, 2)


def _annotation_to_scan() -> dict:
    """``annotation_id -> scan_id``, read once from the database."""
    import sqlite3

    from lungscope.data.lidc import default_database

    connection = sqlite3.connect(f"file:{default_database()}?mode=ro", uri=True)
    try:
        return {
            int(annotation_id): int(scan_id)
            for annotation_id, scan_id in connection.execute(
                "select id, scan_id from annotations"
            )
        }
    finally:
        connection.close()


if __name__ == "__main__":
    sys.exit(main())
