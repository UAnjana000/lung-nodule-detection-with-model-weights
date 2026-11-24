"""Check whether LIDC reader votes survive the existing training-crop geometry."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from lungscope.data.detector_shards import sha256_file
from lungscope.data.lidc import SliceGrid, cluster_nodules, default_database, load_annotations, reader_mask
from lungscope.preprocess.pipeline import _mask_scan, crop_at, load_mask_npz


def check_case(root, row, scans, annotations):
    uid = row["nodule_uid"]
    native = root / "native" / f"{uid}.npz"
    cached = root / "cached" / f"{uid}.npz"
    for path, key in ((native, "native_sha256"), (cached, "cached_sha256")):
        if sha256_file(path) != row[key]:
            raise ValueError(f"unexpected content for {path.name}")
    measured, _ = reconstruct_votes(native, cached, row, scans, annotations)
    return measured


def reconstruct_votes(native, cached, row, scans, annotations, *, individual: bool = False, clusters_by_scan=None):
    uid = row["nodule_uid"]
    scan_id = row["scan_id"]
    scan = scans[scan_id]
    if (scan["patient_id"], scan["series_uid"]) != (row["patient_id"], row["series_uid"]):
        raise ValueError(f"annotation series differs for {uid}")
    hard_native, native_affine, spacing = load_mask_npz(native)
    with np.load(native) as artifact:
        if (str(artifact["series_uid"].item()), int(artifact["n_readers"].item())) != (
            row["series_uid"], row["n_readers"],
        ):
            raise ValueError(f"native mask identity differs for {uid}")
    grid = SliceGrid(float(native_affine[2, 3]), spacing[2], hard_native.shape[0])
    clusters = clusters_by_scan.get(scan_id) if clusters_by_scan is not None else None
    if clusters is None:
        clusters = cluster_nodules(
            {**scan, "scan_id": scan_id}, annotations[scan_id], shape_zyx=hard_native.shape, grid=grid,
        )
        if clusters_by_scan is not None:
            clusters_by_scan[scan_id] = clusters
    cluster = next((cluster for cluster in clusters if cluster.nodule_uid == uid), None)
    if cluster is None:
        raise ValueError(f"the archived nodule has no reconstructed reader cluster for {uid}")
    if cluster.grid != grid:
        raise ValueError(f"native annotation slice grid differs for {uid}")
    n_readers = cluster.n_readers
    if n_readers != row["n_readers"]:
        raise ValueError(f"reader count differs for {uid}")
    votes = np.zeros(hard_native.shape, dtype=np.uint8)
    packed = np.zeros_like(votes) if individual else None
    for index, reader in enumerate(cluster.annotations):
        mask = reader_mask(reader, hard_native.shape, grid)
        votes += mask
        if packed is not None:
            packed |= mask << index
    del mask
    minimum_votes = (n_readers + 1) // 2
    exact_native = np.array_equal(votes >= minimum_votes, hard_native)
    del hard_native

    with np.load(cached) as artifact:
        if (str(artifact["nodule_uid"].item()), str(artifact["patient_id"].item()),
            str(artifact["split"].item())) != (uid, row["patient_id"], row.get("source_split", "train")):
            raise ValueError(f"cached source identity differs for {uid}")
        center = artifact["center_xyz_mm"]
        hard_cached = artifact["mask"]
        cache_spacing = tuple(artifact["mask_spacing_xyz"])
        cache_origin = artifact["mask_origin_xyz"]
    if hard_cached.shape != (128,) * 3 or cache_spacing != (1.0,) * 3:
        raise ValueError(f"unexpected cached geometry for {uid}")
    roi = crop_at(_mask_scan(votes if packed is None else packed, native_affine, spacing, row["series_uid"]), center, 128,
                  cache_spacing, is_mask=True)
    roi_votes = roi.array
    if individual:
        cardinality = np.asarray([index.bit_count() for index in range(256)], dtype=np.uint8)
        roi_votes = cardinality[roi.array]
    exact_cached = np.allclose(roi.origin_xyz, cache_origin, rtol=0, atol=1e-8) and np.array_equal(
        roi_votes >= minimum_votes, hard_cached,
    )
    counts = np.bincount(roi_votes.ravel(), minlength=n_readers + 1).tolist()
    fraction = sum(counts[1:-1]) / sum(counts[1:]) if sum(counts[1:]) else 0.0
    return ({"nodule_uid": uid, "n_readers": n_readers, "native_exact": bool(exact_native),
             "cached_exact": bool(exact_cached), "cache_vote_counts": counts,
             "fractional_vote_fraction": fraction, "reader_annotation_ids": [reader.annotation_id for reader in cluster.annotations]},
            roi.array if individual else roi_votes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("train_split", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--database", type=Path)
    args = parser.parse_args()
    start = time.monotonic()
    manifest = json.loads(args.inputs.read_bytes())
    train_hash = sha256_file(args.train_split)
    if train_hash != manifest["train_split_sha256"]:
        raise ValueError("the frozen train split differs")
    patients = set(pd.read_csv(args.train_split, usecols=["patient_id"]).patient_id)
    rows = manifest["cases"]
    selected_patients = {row["patient_id"] for row in rows}
    if (len(rows) != 12 or len(selected_patients) != 12 or not selected_patients <= patients
        or sorted(row["n_readers"] for row in rows) != [count for count in range(1, 5) for _ in range(3)]):
        raise ValueError("the frozen 12-patient training sample differs")
    database = args.database or default_database()
    scans, annotations = load_annotations(database, scan_ids=tuple(row["scan_id"] for row in rows))
    results = [check_case(args.inputs.parent, row, scans, annotations) for row in rows]
    fractional = sum(row["n_readers"] > 1 and row["fractional_vote_fraction"] >= 0.15 for row in results)
    report = {"input_sha256": sha256_file(args.inputs), "train_split_sha256": train_hash,
              "pylidc_database_sha256": sha256_file(database), "cases": results,
              "multireader_fractional_cases": fractional,
              "pass": fractional >= 6 and all(row["native_exact"] and row["cached_exact"] for row in results),
              "elapsed_seconds": time.monotonic() - start}
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"READER_VOTE_AUDIT exact={sum(row['native_exact'] and row['cached_exact'] for row in results)}/12 "
          f"fractional={fractional}/9 pass={report['pass']}", flush=True)


if __name__ == "__main__":
    main()
