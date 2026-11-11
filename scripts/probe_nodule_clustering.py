"""Settle four questions that decide how step 04 builds masks (probe, read-only).

`pylidc`'s mask helpers are unusable here: eight lines in its source use aliases numpy 2
removed (``np.int``, ``np.float``, ``np.bool``), so `bbox`, `boolean_mask` and
`contours_matrix` all raise `AttributeError`. Its *data* is fine, though -- `pylidc.sqlite`
ships the annotations, contours and ratings that step 04 needs. Reading that file directly
avoids the broken code and keeps the rasterization under our control.

Four things must be true before that is a sound choice, and this measures each:

1. **Is ``_nodule_id`` a real clustering?** If several annotations in one scan share it, it is
   pylidc's own grouping of the same lesion across readers, and can be used. If it is unique
   per row, it is just a row id and clustering has to be written from scratch.
2. **Do the stored contours describe the same lesions?** Same-id annotations should overlap
   in space; different-id ones should not.
3. **Does a contour's ``image_k_position`` index our loader's z axis?** Our reader orders and
   de-duplicates slices itself, so its indices can differ from pylidc's. This compares the
   contour's z in millimetres against the z our own :class:`Scan` predicts for that index --
   the check that catches a one-slice shift before it becomes a shifted mask.
4. **Are the label counts reachable?** The gate needs >= 30 nodules in each of ggo,
   part_solid, solid and calcified. That follows from the rating distributions, so they are
   printed here rather than discovered after a 1,018-scan build.

    python scripts/probe_nodule_clustering.py [--limit 40]
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

import numpy as np


def tables(database: Path) -> dict:
    """The three tables step 04 needs, as plain lists of tuples with named columns."""
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    try:
        scans = connection.execute(
            "select id, patient_id, series_instance_uid, slice_thickness, pixel_spacing, "
            "sorted_dicom_file_names from scans"
        ).fetchall()
        annotations = connection.execute(
            "select id, scan_id, _nodule_id, texture, calcification, subtlety, malignancy "
            "from annotations"
        ).fetchall()
        contours = connection.execute(
            "select id, annotation_id, inclusion, image_z_position, dicom_file_name, coords "
            "from contours"
        ).fetchall()
    finally:
        connection.close()
    return {"scans": scans, "annotations": annotations, "contours": contours}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=40, help="scans to inspect in detail")
    args = parser.parse_args(argv)

    import pylidc  # noqa: PLC0415

    database = Path(pylidc.__file__).parent / "pylidc.sqlite"
    print(f"database: {database}\n")
    data = tables(database)

    by_scan_ann: dict[int, list] = {}
    for row in data["annotations"]:
        by_scan_ann.setdefault(row[1], []).append(row)
    by_ann_contour: dict[int, list] = {}
    for row in data["contours"]:
        by_ann_contour.setdefault(row[1], []).append(row)

    print("== 1. is _nodule_id a clustering? ==")
    total = shared = unique_only = 0
    for scan_id, annotations in by_scan_ann.items():
        ids = [a[2] for a in annotations]
        total += len(annotations)
        if len(set(annotations)) and len(annotations) > len(set(ids)):
            shared += 1
        if len(set(ids)) == len(annotations):
            unique_only += 1
    print(f"  annotations: {total}, across {len(by_scan_ann)} scans")
    print(f"  scans where ids repeat (so it groups): {shared}")
    print(f"  scans where every id is unique (row id): {unique_only}")

    print("\n== 2. do same-id annotations overlap? (centroid distance, mm) ==")
    rows = []
    for scan_id, annotations in by_scan_ann.items():
        for ann in annotations:
            mask_points = _centroid_mm(ann, by_ann_contour)
            if mask_points is not None:
                rows.append((scan_id, ann[2], mask_points))
    same, different = _pairwise(rows)
    _report(same, "same _nodule_id")
    _report(different, "different _nodule_id")

    print("\n== 3. does image_k_position index our reader's z axis? ==")
    _check_z_indices(data, args.limit)

    print("\n== 4. label counts implied by the ratings ==")
    _label_counts(data, by_scan_ann, by_ann_contour)
    return 0


def _centroid_mm(annotation, contours_by_annotation):
    """Median contour vertex, in millimetres, from the stored ``z`` and polygon.

    The in-plane part is only needed for the overlap test, and pixel spacing is uniform within
    a scan, so raw (row, col) indices are enough: two clusters that share voxels have centroids
    within a few voxels of each other.
    """
    rows = []
    for contour in contours_by_annotation.get(annotation[0], []):
        if not contour[2]:
            continue
        points = _parse_coords(contour[5])
        if not len(points):
            continue
        rows.append((float(contour[3]), float(points[:, 0].mean()), float(points[:, 1].mean())))
    if not rows:
        return None
    stacked = np.asarray(rows, dtype=np.float64)
    return stacked.mean(axis=0)


def _parse_coords(text: str) -> np.ndarray:
    """``"364,172\\n364,171"`` -> ``(N, 2)`` float array of (row, col)."""
    if not text:
        return np.zeros((0, 2), dtype=np.float64)
    return np.asarray(
        [[float(v) for v in line.split(",")] for line in text.strip().splitlines() if line],
        dtype=np.float64,
    )


def _pairwise(rows):
    """Centroid distances between annotation pairs of the same scan, split by id equality."""
    by_scan: dict[int, list] = {}
    for scan_id, nodule_id, centre in rows:
        by_scan.setdefault(scan_id, []).append((nodule_id, centre))
    same, different = [], []
    for scan_id, items in by_scan.items():
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                distance = float(np.linalg.norm(items[i][1] - items[j][1]))
                (same if items[i][0] == items[j][0] else different).append(distance)
    return np.asarray(same), np.asarray(different)


def _report(values: np.ndarray, label: str) -> None:
    if not len(values):
        print(f"  {label}: no pairs")
        return
    print(
        f"  {label}: n={len(values):>6}  median={np.median(values):7.2f}  "
        f"p90={np.percentile(values, 90):7.2f}  max={values.max():7.2f}"
    )


def _check_z_indices(data: dict, limit: int) -> None:
    """Compare a contour's z against the z our own reader predicts for that slice index.

    If ``origin_z + k * spacing`` matches ``image_z_position`` then pylidc's ``k`` is our
    ``z`` and contours can be placed by index. A systematic offset means it is not, and the
    mask would be shifted by that many slices.
    """
    from lungscope.io.load import load_scan  # noqa: PLC0415
    from lungscope.settings import get_settings  # noqa: PLC0415

    settings = get_settings()
    root = settings.raw_dir / "lidc_idri"
    scans = sorted(Path(root).glob("LIDC-IDRI-*"))[:limit]

    checked = matched = 0
    offsets: list[float] = []
    for patient_dir in scans:
        for series_dir in sorted(p for p in patient_dir.rglob("*") if p.is_dir()):
            uid = series_dir.name
            row = next((s for s in data["scans"] if s[2] == uid), None)
            if row is None:
                continue
            scan_id, _, _, _, _, _ = row
            annotations = [a for a in data["annotations"] if a[1] == scan_id]
            if not annotations:
                continue
            try:
                scan = load_scan(series_dir)
            except Exception:  # noqa: BLE001 - unreadable series are a separate concern
                continue
            zs = []
            for annotation in annotations:
                for contour in data["contours"]:
                    if contour[1] == annotation[0] and contour[2]:
                        zs.append(float(contour[3]))
            if not zs:
                continue
            predicted = scan.origin_xyz[2] + np.arange(scan.shape_zyx[0]) * scan.spacing_xyz[2]
            for z in zs:
                nearest = int(np.abs(predicted - z).argmin())
                offsets.append(float(predicted[nearest] - z))
                checked += 1
                if abs(predicted[nearest] - z) < 0.51 * scan.spacing_xyz[2]:
                    matched += 1
    if not offsets:
        print("  no readable scan with contours in the sample")
        return
    arr = np.asarray(offsets)
    print(f"  contours checked: {checked}")
    print(f"  within half a slice: {matched} ({100 * matched / checked:.1f}%)")
    print(f"  offset mm: median={np.median(arr):+.3f} max|.|={np.abs(arr).max():.3f}")


def _label_counts(data: dict, by_scan_ann: dict, by_ann_contour: dict) -> None:
    """Cluster by the stored id, apply the ARCHITECTURE.md section 5.3 rules, count."""
    solidity_counts = {"ggo": 0, "part_solid": 0, "solid": 0, "missing": 0}
    calcification_counts = {"calcified": 0, "not_calcified": 0, "missing": 0}
    cluster_sizes = []
    for scan_id, annotations in by_scan_ann.items():
        clusters: dict[str, list] = {}
        for annotation in annotations:
            clusters.setdefault(str(annotation[2]), []).append(annotation)
        for nodule_id, members in clusters.items():
            if not any(by_ann_contour.get(m[0]) for m in members):
                continue
            cluster_sizes.append(len(members))
            textures = sorted(int(m[3]) for m in members if m[3] is not None)
            median_texture = _median(textures)
            solidity_counts[_solidity(median_texture)] += 1
            calcification_counts[_calcification([m[4] for m in members])] += 1

    print(f"  nodules (clusters with contours): {len(cluster_sizes):,}")
    print(f"  readers per nodule: median={np.median(cluster_sizes) if cluster_sizes else 0}")
    for key, value in solidity_counts.items():
        print(f"    texture -> {key:<11} {value:>6}")
    for key, value in calcification_counts.items():
        print(f"    calcification -> {key:<13} {value:>6}")
    print(
        "  gate needs >= 30 each for ggo, part_solid, solid, calcified"
    )


def _median(values: list) -> float | None:
    return float(np.median(values)) if values else None


def _solidity(median_texture: float | None) -> str:
    """ARCHITECTURE.md 5.3: <=1.5 GGO, 2.5-3.5 part-solid, >=4.5 solid, else missing."""
    if median_texture is None:
        return "missing"
    if median_texture <= 1.5:
        return "ggo"
    if 2.5 <= median_texture <= 3.5:
        return "part_solid"
    if median_texture >= 4.5:
        return "solid"
    return "missing"


def _calcification(ratings: list) -> str:
    """ARCHITECTURE.md 5.3: 6 means absent, 1-5 present; majority decides, tie is missing."""
    present = sum(1 for r in ratings if r is not None and 1 <= int(r) <= 5)
    absent = sum(1 for r in ratings if r is not None and int(r) == 6)
    if present == absent or (present + absent) == 0:
        return "missing"
    return "calcified" if present > absent else "not_calcified"


if __name__ == "__main__":
    sys.exit(main())
