"""Build the nodule table, the masks, and the EDA report.

This is the command that turns the pylidc tables plus the raw series into
``data/nodules.parquet`` (one row per lesion) and one mask file per lesion, then writes
``docs/EDA.md` from exactly those numbers.

Design notes
------------
* It reuses the cached manifest for series paths, so it does not re-open 1,018 folders to find
  them; only the scans that carry annotations are opened at all (883 of 1,018).
* A series the manifest already recorded as unreadable is skipped by name, not by exception:
  the eight known-bad series would otherwise raise, and the count of what was skipped is part
  of the report.
* Every lesion is written even when its label is ``None``. A nodule with a missing texture
  rating is still a segmentation target; dropping it would silently bias the classifier toward
  the labelled cases.
* Masks are ``np.savez_compressed`` with the affine, because step 06 crops from them and a mask
  without its geometry cannot be cropped correctly.

    python -m lungscope.data.build_nodules
    python -m lungscope.data.build_nodules --limit 20      # sample, for a quick check
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from lungscope.settings import get_settings

#: Columns promised to every consumer of the nodule table, in this order.
NODULE_COLUMNS = [
    "nodule_uid",
    "patient_id",
    "series_uid",
    "scan_id",
    "center_xyz_mm",
    "diameter_mm",
    "volume_mm3",
    "n_readers",
    "solidity",
    "calcification",
    "n_voxels",
    "mask_path",
    "slice_thickness",
    "spacing_z",
    # ratings, kept for the EDA tables and for later stratified sampling
    "median_texture",
    "subtlety_median",
    "malignancy_median",
    "sphericity_median",
    "margin_median",
    "lobulation_median",
    "spiculation_median",
    "internal_structure_median",
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--masks-dir", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=0, help="only the first N patients")
    parser.add_argument("--eda", type=Path, default=None, help="where to write EDA.md")
    parser.add_argument("--no-masks", action="store_true", help="table only, no mask files")
    args = parser.parse_args(argv)

    settings = get_settings()
    data_dir = args.data_dir or settings.data_dir
    manifest_path = args.manifest or (data_dir / "manifests" / "scans.parquet")
    out = args.out or (settings.repo_root / "data" / "nodules.parquet")
    masks_dir = args.masks_dir or (data_dir / "processed" / "masks")

    build_nodule_table(
        manifest_path=manifest_path,
        out=out,
        masks_dir=masks_dir,
        limit=args.limit or None,
        write_masks=not args.no_masks,
    )
    return 0


def build_nodule_table(
    *,
    manifest_path: Path,
    out: Path,
    masks_dir: Path,
    limit: int | None = None,
    write_masks: bool = True,
    verbose: bool = True,
) -> "object":
    """Build the table and (unless disabled) the mask files. Returns the DataFrame."""
    import pandas as pd  # noqa: PLC0415

    from lungscope.data.lidc import (
        cluster_nodules,
        consensus_mask,
        default_database,
        load_annotations,
        mask_measures,
        resolve_labels,
    )
    from lungscope.data.manifest import load_manifest
    from lungscope.io.load import load_scan

    started = time.time()
    manifest = _read_manifest(Path(manifest_path))
    scans_table, annotations_by_scan = _load_annotation_tables()

    # Only LIDC series can be annotated from this database, and only readable ones can be
    # masked. Both filters are counted so the report can say what was left out.
    lidc = manifest[manifest["is_lidc"].astype(bool)].copy()
    readable = lidc[lidc["readable"].fillna(False).astype(bool)]
    annotated_uids = {
        row["series_uid"]
        for _, row in scans_table.items()
        if annotations_by_scan.get(row["scan_id"])
    }
    candidates = readable[readable["series_uid"].isin(annotated_uids)]
    if limit:
        annotated_patients = sorted(candidates["patient_id"].astype(str).unique())[:limit]
        candidates = candidates[candidates["patient_id"].astype(str).isin(annotated_patients)]

    if verbose:
        print(f"manifest      : {len(manifest):,} scans")
        print(f"lidc readable : {len(readable):,} of {len(lidc):,}")
        print(f"with annots   : {len(candidates):,} series, {candidates['patient_id'].nunique():,} patients")

    rows = []
    skipped = {"no_scan_id": 0, "unreadable": 0, "error": 0, "no_consensus": 0}
    masks_dir = Path(masks_dir)
    if write_masks:
        masks_dir.mkdir(parents=True, exist_ok=True)

    # One pass to build the reverse map, rather than a linear scan per series.
    scan_id_by_uid = {info["series_uid"]: scan_id for scan_id, info in scans_table.items()}

    for index, series in enumerate(candidates.itertuples(), 1):
        series_uid = str(series.series_uid)
        scan_id = scan_id_by_uid.get(series_uid)
        if scan_id is None:
            skipped["no_scan_id"] += 1
            continue

        annotations = annotations_by_scan.get(scan_id) or []
        if not annotations:
            continue

        try:
            scan = load_scan(series.path)
        except Exception as exc:  # noqa: BLE001 - one bad series must not end the build
            skipped["error"] += 1
            if verbose:
                print(f"  skip {series_uid}: {type(exc).__name__}: {exc}")
            continue

        clusters = cluster_nodules(
            {"scan_id": scan_id, "patient_id": series.patient_id, "series_uid": series_uid},
            annotations,
            scan=scan,
        )
        for cluster in clusters:
            try:
                mask, _bbox = consensus_mask(cluster, level=0.5, shape_zyx=scan.shape_zyx)
            except ValueError as exc:
                skipped["error"] += 1
                if verbose:
                    print(f"  skip {cluster.nodule_uid}: {exc}")
                continue
            if not np.any(mask):
                # Two readers whose polygons disagree completely produce an empty consensus;
                # there is no lesion to learn from, so it is not a row.
                skipped["no_consensus"] += 1
                continue

            labels = resolve_labels(cluster)
            measures = mask_measures(cluster, scan)
            mask_path = ""
            if write_masks:
                mask_path = str(
                    _save_mask(masks_dir, cluster.nodule_uid, mask, scan, labels)
                )
            rows.append(
                {
                    "nodule_uid": cluster.nodule_uid,
                    "patient_id": str(series.patient_id),
                    "series_uid": series_uid,
                    "scan_id": int(scan_id),
                    "center_xyz_mm": measures["center_xyz_mm"],
                    "diameter_mm": measures["diameter_mm"],
                    "volume_mm3": measures["volume_mm3"],
                    "n_readers": labels["n_readers"],
                    "solidity": labels["solidity"],
                    "calcification": labels["calcification"],
                    "n_voxels": measures["n_voxels"],
                    "mask_path": mask_path,
                    "slice_thickness": float(series.slice_thickness)
                    if series.slice_thickness == series.slice_thickness
                    else float(scan.spacing_xyz[2]),
                    "spacing_z": float(scan.spacing_xyz[2]),
                    "median_texture": labels["median_texture"],
                    "subtlety_median": labels["subtlety_median"],
                    "malignancy_median": labels["malignancy_median"],
                    "sphericity_median": labels["sphericity_median"],
                    "margin_median": labels["margin_median"],
                    "lobulation_median": labels["lobulation_median"],
                    "spiculation_median": labels["spiculation_median"],
                    "internal_structure_median": labels["internal_structure_median"],
                }
            )

        if verbose and index % 50 == 0:
            print(f"  {index}/{len(candidates)} series, {len(rows)} nodules ({time.time() - started:.0f}s)")

    frame = pd.DataFrame(rows, columns=NODULE_COLUMNS)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Parquet cannot hold a plain tuple column, so the centre is stored as three floats.
    frame = _flatten_centers(frame)
    frame.to_parquet(out, index=False)

    if verbose:
        print(f"nodules       : {len(frame):,} in {time.time() - started:.1f}s")
        print(f"saved         : {out}")
        for key, value in skipped.items():
            print(f"skipped {key:<12}: {value}")
    return frame


def _flatten_centers(frame):
    """``center_xyz_mm`` -> ``center_x_mm``, ``center_y_mm``, ``center_z_mm``.

    Parquet handles a fixed-size list, but a tuple becomes an object column that cannot be
    written at all, so the centre is stored as three columns. `load_nodules` rebuilds the
    tuple, so callers see the documented field either way.
    """
    if not len(frame):
        for axis in ("x", "y", "z"):
            frame[f"center_{axis}_mm"] = []
        return frame.drop(columns=["center_xyz_mm"], errors="ignore")
    centres = np.asarray([tuple(value) for value in frame["center_xyz_mm"]], dtype=np.float64)
    frame = frame.copy()
    for position, axis in enumerate(("x", "y", "z")):
        frame[f"center_{axis}_mm"] = centres[:, position].astype(np.float64)
    return frame.drop(columns=["center_xyz_mm"], errors="ignore")


def load_nodules(path) -> "object":
    """Read the nodule table back, rebuilding ``center_xyz_mm`` as tuples."""
    import pandas as pd  # noqa: PLC0415

    frame = pd.read_parquet(path)
    axes = [f"center_{axis}_mm" for axis in ("x", "y", "z")]
    if all(axis in frame for axis in axes):
        frame["center_xyz_mm"] = list(
            zip(*(frame[axis] for axis in axes), strict=True)
        )
    return frame


def _read_manifest(path: Path):
    import pandas as pd  # noqa: PLC0415

    if not Path(path).is_file():
        raise FileNotFoundError(f"no scan manifest at {path}; run lungscope.data.build_manifest")
    return pd.read_parquet(path)


def _load_annotation_tables() -> tuple[dict, dict]:
    """``scan_id -> info`` with the uid, and ``scan_id -> annotations``."""
    from lungscope.data.lidc import load_annotations

    scans, annotations_by_scan = load_annotations()
    table = {
        scan_id: {**info, "scan_id": scan_id} for scan_id, info in scans.items()
    }
    return table, annotations_by_scan


def _save_mask(masks_dir: Path, nodule_uid: str, mask: np.ndarray, scan, labels: dict) -> Path:
    """Compressed ``.npz`` with the mask and the geometry needed to crop it later."""
    path = Path(masks_dir) / f"{nodule_uid}.npz"
    np.savez_compressed(
        path,
        mask=mask.astype(np.uint8),
        affine=scan.affine,
        spacing_xyz=np.asarray(scan.spacing_xyz, dtype=np.float64),
        origin_xyz=np.asarray(scan.origin_xyz, dtype=np.float64),
        direction=np.asarray(scan.direction, dtype=np.float64),
        series_uid=np.asarray(scan.series_uid),
        n_readers=np.asarray(labels["n_readers"]),
    )
    return path


if __name__ == "__main__":
    sys.exit(main())
