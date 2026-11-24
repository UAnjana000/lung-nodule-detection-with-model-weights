"""Compare fixed detector proposals against the two native lung-mask policies."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tarfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from colab_gate_e import verified_download
from colab_stage_c import _rclone
from compare_detector_predictions import _events, _operating_point
from download_lidc import _download_series_batch, _preferred_sources, _series_frame

from lungscope.data.detector_shards import sha256_file
from lungscope.eval.end_to_end import _truths
from lungscope.eval.froc import compute_froc
from lungscope.io.load import load_scan
from lungscope.preprocess.lungmask import LungMaskParameters, candidate_box_contacts_lung, candidate_in_lung, lung_mask
from lungscope.settings import get_settings


OUTPUT = "gdrive:lungscope/runs/end-to-end/box-validation-151-v1"
NATIVE_META_SHA = "7c7d4d6e67d617fec0ab645794e37c526ee8289af425e2a4421893f6a602e3b1"
DETECTOR_SHA = "c9b088051343b2e2936bf148c14597cf30b014567be93fffb9ee43329b99a239"
CORPUS_SHA = "0fec44d6a832c1635a41f4194b5ce6d238bada62b1544ee96ac85e199f64173b"
SCORE = 0.7904621958732605


def rows_digest(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True, allow_nan=False).encode()).hexdigest()


def paired_policy_scores(centre, box, inventory, truth_rows):
    patient_by_scan = dict(zip(inventory.series_uid, inventory.patient_id, strict=True))
    if set(centre) != set(box) or set(centre) != set(patient_by_scan):
        raise ValueError("the policy arms do not include the same readable scans")
    truths, ignores = defaultdict(list), defaultdict(list)
    for row in truth_rows:
        if row["series_uid"] in patient_by_scan and row["n_readers"] >= 1:
            (truths if row["n_readers"] >= 3 else ignores)[row["series_uid"]].append(row)
    flat_truths = [row for group in truths.values() for row in group]
    flat_ignores = [row for group in ignores.values() for row in group]
    patients = sorted(set(patient_by_scan.values()))
    indices = {patient: i for i, patient in enumerate(patients)}
    scan_counts = np.bincount([indices[patient] for patient in patient_by_scan.values()], minlength=len(patients))
    truth_counts = np.bincount([indices[patient_by_scan[row["series_uid"]]] for row in flat_truths], minlength=len(patients))
    rng = np.random.default_rng(17)
    weights = np.asarray([np.bincount(rng.integers(len(patients), size=len(patients)), minlength=len(patients))
                          for _ in range(2_000)])
    events = [_events(saved, truths, ignores, patient_by_scan, patients) for saved in (centre, box)]
    differences = []
    for counts in weights:
        n_scans, n_truth = int(counts @ scan_counts), int(counts @ truth_counts)
        first, second = [_operating_point(event, counts, n_scans, n_truth)[0] for event in events]
        differences.append(second - first)
    labels = ("centre", "box_union")
    by_policy = {}
    for label, saved, (_, is_true, scores) in zip(labels, (centre, box), events, strict=True):
        selected = scores >= SCORE
        table = compute_froc([row for uid in sorted(saved) for row in saved[uid]], flat_truths, flat_ignores,
                             scan_count=len(patient_by_scan))
        by_policy[label] = {"froc": table, "fixed_score_hits": int((is_true & selected).sum()),
                            "fixed_score_misses": len(flat_truths) - int((is_true & selected).sum()),
                            "fixed_score_false_positives": int((~is_true & selected).sum())}
    return {"policies": by_policy, "fixed_score": SCORE, "patients": len(patients),
            "paired_delta_at_one_fp_95ci": np.quantile(differences, [0.025, 0.975]).tolist()}


def apply_policies(scan, rows):
    if not rows:
        return [], []
    mask = lung_mask(scan, config=LungMaskParameters())
    centre, box = [], []
    for row in rows:
        if candidate_in_lung(scan, mask, row["center_xyz"], margin_mm=3.0):
            centre.append(row)
            box.append(row)
        elif candidate_box_contacts_lung(scan, mask, row["box_voxel_xyz"], row["box_lps_affine"]):
            box.append(row)
    return centre, box


def verify_inputs(inventory, raw, partial):
    identity = raw["identity"]
    if (identity["split"], identity["corpus_sha256"], identity["weights_sha256"], identity["prediction_geometry"]) != (
        "val", CORPUS_SHA, DETECTOR_SHA, "center_lps_and_voxel_box_v1",
    ):
        raise ValueError("wrong detector, validation split, or archive geometry")
    proposals = raw["predictions_by_scan"]
    known = set(inventory.series_uid)
    if not proposals or len(known) != 151 or not set(proposals) <= known or (not partial and set(proposals) != known):
        raise ValueError("detector proposal archive does not match the selected validation cohort")
    for uid, rows in proposals.items():
        for row in rows:
            if (row["series_uid"] != uid or len(row["center_xyz"]) != 3 or len(row["box_voxel_xyz"]) != 6
                or not np.isfinite([*row["center_xyz"], *row["box_voxel_xyz"], row["score"]]).all()
                or np.asarray(row["box_lps_affine"]).shape != (4, 4) or not np.isfinite(row["box_lps_affine"]).all()):
                raise ValueError(f"invalid detector geometry in {uid}")
    return {uid: [row for row in rows if row["score"] >= 0.02] for uid, rows in proposals.items()}


def publish(path, folder):
    remote = f"{folder}/{path.name}"
    _rclone("copyto", str(path), remote, "--immutable", "--checksum", "--tpslimit", "2")
    receipt = json.loads(_rclone("lsjson", remote, "--stat", "--hash", "--hash-type", "SHA-256").stdout)
    digest = sha256_file(path)
    if receipt["Hashes"]["sha256"] != digest or receipt["Size"] != path.stat().st_size:
        raise ValueError(f"DICOM policy evidence differs for {path.name}")
    print(f"NATIVE_POLICY_PUBLISHED {path.name} {digest}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prediction_file")
    parser.add_argument("prediction_sha256")
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    start = time.monotonic()
    if Path(args.prediction_file).name != args.prediction_file:
        raise ValueError("supply a named prediction archive in the project Drive directory")
    work = get_settings().runs_dir / "native-box-policy"
    work.mkdir(parents=True, exist_ok=True)
    native = work / "validation-native-metadata-v1.tar"
    prediction = work / args.prediction_file
    verified_download(f"{OUTPUT}/{native.name}", native, NATIVE_META_SHA)
    verified_download(f"{OUTPUT}/{prediction.name}", prediction, args.prediction_sha256)
    with tarfile.open(native) as archive:
        archive.extractall(work, filter="data")
    inventory = pd.read_parquet(work / "inventory.parquet")
    patient_ids = set(pd.read_csv(work / "val.csv", usecols=["patient_id"]).patient_id)
    if not set(inventory.patient_id) <= patient_ids or inventory.patient_id.nunique() != 149:
        raise ValueError("native validation membership changed")
    truth_rows = list(_truths(pd.read_parquet(work / "annotations.parquet")))
    if sum(row["n_readers"] >= 3 for row in truth_rows) != 212 or len(truth_rows) != 413:
        raise ValueError("native validation truth labels changed")
    raw = json.loads(prediction.read_bytes())
    proposals = verify_inputs(inventory, raw, args.partial)
    selected = inventory[inventory.series_uid.isin(proposals)].copy()
    client, indexed = _series_frame()
    if client.get_idc_version() != "v25":
        raise ValueError("native IDC input version differs")
    indexed = selected.merge(indexed, left_on="series_uid", right_on="SeriesInstanceUID", validate="one_to_one")
    if (len(indexed) != len(selected) or not indexed.patient_id.eq(indexed.PatientID).all()
        or not indexed.study_uid.eq(indexed.StudyInstanceUID).all() or not indexed.instances.eq(indexed.instanceCount).all()):
        raise ValueError("native IDC validation inventory differs")
    output = f"{OUTPUT}/native-policy/{args.prediction_sha256}"
    identity = {"archive_sha256": args.prediction_sha256, "metadata_sha256": NATIVE_META_SHA,
                "policy_source_sha256": sha256_file(Path(__file__)), "centre_margin_mm": 3.0,
                "frozen_score": SCORE, "idc_version": client.get_idc_version()}
    existing = set(_rclone("lsf", output, "--files-only", check=False).stdout.splitlines())
    centre, box, native_evidence = {}, {}, {}
    data = work / "dicom"
    data.mkdir(exist_ok=True)
    for offset in range(0, len(indexed), 12):
        batch = indexed.iloc[offset:offset + 12]
        path = work / f"native-policy-{offset:03d}.json"
        if path.name in existing:
            remote = f"{output}/{path.name}"
            info = json.loads(_rclone("lsjson", remote, "--stat", "--hash", "--hash-type", "SHA-256").stdout)
            verified_download(remote, path, info["Hashes"]["sha256"])
            results = json.loads(path.read_bytes())
            if results["identity"] != identity or set(results["cases"]) != set(batch.series_uid):
                raise ValueError("native policy checkpoint has different inputs")
        else:
            paths = {row.series_uid: data / row.patient_id / row.study_uid / row.series_uid for row in batch.itertuples()}
            missing = batch.series_uid.tolist()
            for source in _preferred_sources():
                if missing:
                    try:
                        _download_series_batch(client, missing, data, source)
                    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                        print(f"NATIVE_POLICY_SOURCE_FAILURE source={source} error={type(exc).__name__}", flush=True)
                    missing = [row.series_uid for row in batch.itertuples()
                               if len(list(paths[row.series_uid].glob("*.dcm"))) != row.instances]
            if missing:
                raise IOError(f"{len(missing)} native validation series are incomplete")
            results = {"identity": identity, "cases": {}}
            for row in batch.itertuples():
                uid, folder = row.series_uid, paths[row.series_uid]
                files = sorted(folder.glob("*.dcm"))
                if sum(file.stat().st_size for file in files) != row.bytes:
                    raise ValueError(f"native series byte count differs for {uid}")
                scan = load_scan(folder)
                if scan.series_uid != uid or scan.source_format != "dicom":
                    raise ValueError(f"native scan identity differs for {uid}")
                a, b = apply_policies(scan, proposals[uid])
                results["cases"][uid] = {"centre": a, "box": b, "shape_zyx": scan.shape_zyx,
                                         "spacing_xyz": scan.spacing_xyz, "dicom_bytes": int(row.bytes),
                                         "dicom_sha256": rows_digest([sha256_file(file) for file in files])}
            path.write_text(json.dumps(results, allow_nan=False) + "\n", encoding="utf-8")
            publish(path, output)
        for uid, case in results["cases"].items():
            centre[uid], box[uid] = case.pop("centre"), case.pop("box")
            native_evidence[uid] = case
        print(f"NATIVE_POLICY_SCANS completed={len(centre)} elapsed={time.monotonic() - start:.1f}", flush=True)
    report = paired_policy_scores(centre, box, selected, truth_rows)
    report.update(scope="partial, selected validation series" if args.partial else "full frozen validation",
                  identity=identity,
                  native_evidence=native_evidence, elapsed_seconds=time.monotonic() - start)
    path = work / "native-policy-report.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    publish(path, output)


if __name__ == "__main__":
    main()
