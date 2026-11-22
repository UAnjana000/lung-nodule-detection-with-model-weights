"""Compare two saved nodule validation predictions by paired patient resampling."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

from lungscope.data.detector_shards import sha256_file
from lungscope.train.classifier import encode_batch


def _load(path):
    rows = json.loads(path.read_text(encoding="utf-8"))
    by_id = {row["nodule_uid"]: row for row in rows}
    if len(rows) != len(by_id) or not rows:
        raise ValueError(f"empty or nonunique validation case list in {path}")
    return by_id


def _classification_scores(left, right):
    n_cases = len(left)
    tasks = ("solidity", "calcification")
    labels = [[row[task] for row in left] for task in tasks]
    if any([row[task] for row in right] != expected for task, expected in zip(tasks, labels)):
        raise ValueError("the two classifier prediction sets carry different validation labels")
    targets = [encode_batch(values, task, n_cases) for values, task in zip(labels, tasks)]
    (solidity, sol_keep), (calcification, calc_keep) = [tuple(value.numpy() for value in pair) for pair in targets]
    sol_keep, calc_keep = sol_keep.astype(bool), calc_keep.astype(bool)
    logits = [np.asarray([row["logits"] for row in candidate], dtype=np.float64) for candidate in (left, right)]
    if any(array.shape != (n_cases, 4) or not np.isfinite(array).all() for array in logits):
        raise ValueError("each validation nodule needs four finite logits")
    solid_predictions = [array[sol_keep, :3].argmax(axis=1) for array in logits]
    calcium_scores = [array[calc_keep, 3] for array in logits]
    calc_truth = calcification[calc_keep]

    def score(weights):
        sol_weight, calc_weight = weights[sol_keep], weights[calc_keep]
        if not sol_weight.any() or len(np.unique(calc_truth[calc_weight > 0])) != 2:
            return None
        macro = [f1_score(solidity[sol_keep], prediction, labels=[0, 1, 2], average="macro",
                          sample_weight=sol_weight, zero_division=0) for prediction in solid_predictions]
        auc = [roc_auc_score(calc_truth, values, sample_weight=calc_weight) for values in calcium_scores]
        return np.asarray((macro, auc)).T

    return ("macro_f1", "calc_auroc"), score


def _segmentation_scores(left, right):
    keys = ("dice", "hd95_mm", "diameter_abs_mm", "volume_rel_pct")
    values = np.asarray([[[row[key] for key in keys] for row in cases] for cases in (left, right)])
    if not np.isfinite(values).all():
        raise ValueError("segmentation validation scores must be finite")

    def score(weights):
        return np.average(values, axis=1, weights=weights)

    return keys, score


def compare(task, first, second, *, bootstraps=2000, seed=17):
    files = (first, second)
    left, right = [_load(path) for path in files]
    if set(left) != set(right):
        raise ValueError("predictions were made on different validation cohorts")
    order = sorted(left)
    paired = [[data[uid] for uid in order] for data in (left, right)]
    membership = [[row["patient_id"] for row in cases] for cases in paired]
    if membership[0] != membership[1]:
        raise ValueError("validation patient identities do not match")
    patients, inverse = np.unique(membership[0], return_inverse=True)
    n_patients = len(patients)
    keys, score = (_classification_scores if task == "classifier" else _segmentation_scores)(*paired)
    observed = score(np.ones(len(order), dtype=int))
    if observed is None:
        raise ValueError("validation does not contain enough labelled examples")
    changes = []
    rng = np.random.default_rng(seed)
    for _ in range(bootstraps):
        multiplicity = np.bincount(rng.integers(n_patients, size=n_patients), minlength=n_patients)
        result = score(multiplicity[inverse])
        if result is not None:
            changes.append(result[1] - result[0])
    intervals = np.quantile(changes, [0.025, 0.975], axis=0).T.tolist()
    return {
        "task": task, "n_cases": len(order), "n_patients": n_patients, "seed": seed,
        "prediction_sha256": {role: sha256_file(path) for role, path in zip(("first", "second"), files)},
        "scored_patient_resamples": len(changes),
        "metrics": {key: {"first": float(before), "second": float(after),
                          "delta": float(after - before), "delta_ci95": bounds}
                    for key, before, after, bounds in zip(keys, *observed, intervals)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("classifier", "segmenter"))
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.task, args.first, args.second)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
