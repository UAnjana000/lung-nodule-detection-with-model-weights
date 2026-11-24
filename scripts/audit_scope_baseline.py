"""Score existing LungScope validation receipts for a possible solidity scope comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

from lungscope.data.detector_shards import sha256_file
from lungscope.eval.cls_metrics import CLASS_NAMES, summarize
from lungscope.train.classifier import encode_batch


CLASSIFIER_SHA = "cf2a18d073423801cecab650d15a52a07a500d68ee92d0afcfd64ac690857cb5"
SEGMENTER_SHA = "77a7cafaf4c72e4f80fd520048388e44fbb36a977d25c64431330b0e34fb9168"
PREDICTION_SHAS = (
    "36c0eb4924bac010309672c67df68fcd1697db28d0081f35c89306373360d05f",
    "7c5ba016a770129717dc3ed6e37df8eca8112e0f0ce01bb50cb19516118ad793",
    "6370d151a36148b09b27a6c1d780bb5a09c263bbc98e9fb962bb987f833b6dfa",
)
CALC_THRESHOLD = 0.34765443205833435


def load_rows(path, digest):
    if sha256_file(path) != digest:
        raise ValueError(f"the archived validation receipt differs: {path}")
    rows = json.loads(path.read_bytes())
    by_id = {row["nodule_uid"]: row for row in rows}
    if len(rows) != 412 or len(by_id) != len(rows):
        raise ValueError(f"expected 412 distinct validation nodules: {path}")
    return by_id


def segmenter_summary(ids, centred, shifted):
    keys = {"centred_dice": "dice", "centred_hd95_mm": "hd95_mm", "centred_diameter_mae_mm": "diameter_abs_mm",
            "centred_volume_relative_error_pct": "volume_rel_pct"}
    result = {metric: float(np.mean([centred[uid][source] for uid in ids])) for metric, source in keys.items()}
    result["shift5_dice"] = float(np.mean([shifted[uid]["dice"] for uid in ids]))
    result["shift5_dice_drop"] = result["centred_dice"] - result["shift5_dice"]
    return result


def audit(classifier_path, centred_path, shifted_path):
    paths = classifier_path, centred_path, shifted_path
    classifier, centred, shifted = [load_rows(path, digest) for path, digest in zip(paths, PREDICTION_SHAS, strict=True)]
    membership = [{uid: row["patient_id"] for uid, row in arm.items()} for arm in (classifier, centred, shifted)]
    if membership[0] != membership[1] or membership[0] != membership[2] or len(set(membership[0].values())) != 135:
        raise ValueError("the validation receipts do not identify the same nodules and patients")

    ids = list(classifier)
    logits = torch.tensor([classifier[uid]["logits"] for uid in ids], dtype=torch.float32)
    solidity = [classifier[uid]["solidity"] for uid in ids]
    calcium = [classifier[uid]["calcification"] for uid in ids]
    labels, labelled = encode_batch(solidity, "solidity", len(ids))
    labels = labels.numpy()
    labelled = labelled.numpy()
    predictions = logits[:, :3].argmax(dim=1).numpy()
    withheld = predictions == 0
    supported = labelled & (labels != 0)

    coverage = {}
    for index, name in enumerate(CLASS_NAMES):
        group = labelled & (labels == index)
        count = int(group.sum())
        withheld_count = int((group & withheld).sum())
        coverage[name] = {"reference_cases": count, "withheld": withheld_count, "shown": count - withheld_count}
    coverage["unresolved"] = {"reference_cases": int((~labelled).sum()), "withheld": int((~labelled & withheld).sum())}

    supported_ids = [uid for uid, included in zip(ids, supported, strict=True) if included]
    supported_f1 = f1_score(labels[supported], predictions[supported], labels=[1, 2], average="macro", zero_division=0)
    return {
        "study": "archived classifier display-only withholding reference",
        "classifier_weights_sha256": CLASSIFIER_SHA,
        "segmenter_weights_sha256": SEGMENTER_SHA,
        "prediction_sha256": dict(zip(("classifier", "centred", "shift5"), PREDICTION_SHAS, strict=True)),
        "original_validation": summarize(logits, solidity, calcium, threshold=CALC_THRESHOLD),
        "original_segmentation": segmenter_summary(ids, centred, shifted),
        "coverage_by_reference": coverage,
        "known_solid_and_part_solid": {
            "count": len(supported_ids),
            "patient_count": len({classifier[uid]["patient_id"] for uid in supported_ids}),
            "two_class_f1_counting_withheld_as_misses": float(supported_f1),
            **segmenter_summary(supported_ids, centred, shifted),
        },
        "withholding_rule": "withhold the solidity output when the archived top class is ground-glass",
        "withheld_solidity_total": int(withheld.sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("classifier_predictions", type=Path)
    parser.add_argument("centred_predictions", type=Path)
    parser.add_argument("shifted_predictions", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    report = audit(args.classifier_predictions, args.centred_predictions, args.shifted_predictions)
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    print(f"SOLIDITY_SCOPE_BASELINE {args.out} {sha256_file(args.out)}", flush=True)


if __name__ == "__main__":
    main()
