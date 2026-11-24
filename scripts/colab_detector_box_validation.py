"""Archive detector boxes for the frozen 151 validation scans after native-anchor checks."""

from __future__ import annotations

import argparse
import json
import re
import time

import numpy as np
import torch
from colab_gate_e import ROOT, restore_compact, verified_download
from colab_stage_c import _rclone
from scipy.optimize import linear_sum_assignment

from lungscope.config import get_config
from lungscope.data.detector_shards import sha256_file
from lungscope.settings import get_settings
from lungscope.train.common import load_yaml
from lungscope.train.detector import evaluate_split, validation_corpus


OUTPUT = f"{ROOT}/runs/end-to-end/box-validation-151-v1"
ANCHORS = f"{ROOT}/runs/end-to-end/colab-native-five-margin-v1/box-contact-pilot-v1"
DETECTOR_SHA = "c9b088051343b2e2936bf148c14597cf30b014567be93fffb9ee43329b99a239"
COMPACT_SHA = "6030e26c9309676b354759adb267565763252a6fdd4bc9a9e84b1d3bb4c83f8c"
CORPUS_SHA = "0fec44d6a832c1635a41f4194b5ce6d238bada62b1544ee96ac85e199f64173b"
PILOT_DIGESTS = (
    "9de1691524ad6b427089fda4384ea7e3f0347c8b97b3a7b402cfc0ac16d637c7",
    "9e2482890411a059ed67bed972f110025d8f90651dc9e40ab3dc57e08aab45d2",
    "19ee32c8d29786dc5dab0c6dfe8bd9730c917332f0170166d8897344e8440ffd",
    "0a7935b263b7eb6958ac5bf48c867966ee13389827406d79a39da072a75b61b0",
    "dc5fed964148db072268e440573f9410e63480d0d23302f22a73db030b077b46",
)


def compare_anchor(native, compact):
    """Compare all stored boxes at the archived score cutoff, independent of row ordering."""
    compact = [row for row in compact if row["score"] >= 0.02]
    result = {"native_count": len(native), "compact_count": len(compact), "pass": False}
    if len(native) != len(compact) or not native:
        return result
    centers = [np.asarray([row["center_xyz"] for row in rows]) for rows in (native, compact)]
    distances = np.linalg.norm(centers[0][:, None, :] - centers[1][None, :, :], axis=-1)
    left, right = linear_sum_assignment(distances)
    paired = [(native[i], compact[j]) for i, j in zip(left, right, strict=True)]
    result.update(center_error_mm=float(distances[left, right].max()),
                  score_error=max(abs(a["score"] - b["score"]) for a, b in paired),
                  voxel_box_error=max(float(np.max(np.abs(np.subtract(a["box_voxel_xyz"], b["box_voxel_xyz"]))))
                                      for a, b in paired),
                  affine_error=max(float(np.max(np.abs(np.subtract(a["box_lps_affine"], b["box_lps_affine"]))))
                                   for a, b in paired))
    result["pass"] = (result["center_error_mm"] <= 0.02 and result["score_error"] <= 0.002
                      and result["voxel_box_error"] <= 0.03 and result["affine_error"] <= 0.0001)
    return result


def publish_verified(path):
    remote = f"{OUTPUT}/{path.name}"
    _rclone("copyto", str(path), remote, "--checksum", "--tpslimit", "2")
    info = json.loads(_rclone("lsjson", remote, "--stat", "--hash", "--hash-type", "SHA-256").stdout)
    digest = sha256_file(path)
    if info["Hashes"]["sha256"] != digest or info["Size"] != path.stat().st_size:
        raise ValueError(f"published archive differs for {path.name}")
    print(f"DETECTOR_BOX_PUBLISHED {path.name} {info['Size']} {digest}", flush=True)


def restore_checkpoint(path, existing, requested):
    if requested is not None:
        evaluation_id, digest = requested
        if path.name != f"predictions-{evaluation_id}.json":
            raise ValueError("detector evaluator identity differs from the required continuation")
        if path.name not in existing:
            raise FileNotFoundError("the required detector prediction archive is missing from Drive")
        verified_download(f"{OUTPUT}/{path.name}", path, digest)
    elif path.name in existing:
        remote = f"{OUTPUT}/{path.name}"
        receipt = json.loads(_rclone("lsjson", remote, "--stat", "--hash", "--hash-type", "SHA-256").stdout)
        verified_download(remote, path, receipt["Hashes"]["sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", nargs=2, metavar=("EVALUATION_ID", "ARCHIVE_SHA256"),
                        help="require the exact partial archive before running inference")
    args = parser.parse_args()
    if args.resume and any(not re.fullmatch(r"[0-9a-f]{64}", item) for item in args.resume):
        parser.error("resume requires a lowercase evaluation ID and archive SHA-256")
    start = time.monotonic()
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 12 * 1024**3:
        raise RuntimeError("12 GiB of free GPU memory is required for the detector comparison")
    torch.set_num_threads(2)
    settings = get_settings()
    work = settings.runs_dir / "box-validation-151-v1"
    work.mkdir(parents=True, exist_ok=True)
    source = settings.repo_root / "configs/detector_validation.json"
    spec = json.loads(source.read_bytes())
    if sha256_file(settings.splits_dir / "val.csv") != spec["split_sha256"]:
        raise ValueError("the archived validation split bytes differ")
    weights = work / "selected-detector.pt"
    verified_download(f"{ROOT}/runs/detector/gate-e/best.pt", weights, DETECTOR_SHA)
    anchors = {}
    for i, digest in enumerate(PILOT_DIGESTS, 1):
        anchor = work / f"candidates-{i:02d}.json"
        verified_download(f"{ANCHORS}/{anchor.name}", anchor, digest)
        rows = json.loads(anchor.read_bytes())
        series = {row["series_uid"] for row in rows}
        if len(series) != 1 or anchors.keys() & series:
            raise ValueError("the five native anchor series changed")
        anchors[series.pop()] = rows

    cache = get_config().cache_dir("detector")
    restored_digest = restore_compact(work, cache, COMPACT_SHA, sha256_file(source))
    records, digest = validation_corpus(cache)
    if digest != restored_digest or digest != CORPUS_SHA or len(records) != 151:
        raise ValueError("the compact detector corpus changed")
    by_uid = {meta["series_uid"]: (image, meta) for image, meta in records}
    ordered = [by_uid[uid] for uid in anchors]
    ordered.extend(record for record in records if record[1]["series_uid"] not in anchors)
    existing = set(_rclone("lsf", OUTPUT, "--files-only", check=False).stdout.splitlines())

    def restore_predictions(path):
        restore_checkpoint(path, existing, args.resume)

    checks = {}
    def validate_prediction(uid, found):
        if uid not in anchors:
            return
        checks[uid] = compare_anchor(anchors[uid], found)
        if not checks[uid]["pass"] or len(checks) == len(anchors):
            path = work / "compact-native-anchors.json"
            path.write_text(json.dumps({"cases": checks, "pilot_prediction_sha256": PILOT_DIGESTS,
                                        "compact_sha256": COMPACT_SHA}, indent=2, allow_nan=False) + "\n",
                            encoding="utf-8")
            publish_verified(path)
        if not checks[uid]["pass"]:
            raise ValueError(f"compact detector predictions differ from native DICOM anchor {uid}")

    cfg = load_yaml(settings.repo_root / "configs/detector.yaml")
    result = evaluate_split(cache, cfg, weights, corpus=(ordered, digest), prediction_dir=work,
                            on_checkpoint=publish_verified, restore_predictions=restore_predictions,
                            include_boxes=True, validate_prediction=validate_prediction)
    if len(checks) != len(anchors) or result["n_scans"] != 151 or result["n_truths"] != 212:
        raise ValueError("the archive is incomplete")
    result["elapsed_seconds"] = time.monotonic() - start
    path = work / "raw-detector-froc.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    publish_verified(path)


if __name__ == "__main__":
    main()
