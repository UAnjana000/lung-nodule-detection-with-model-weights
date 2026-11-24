"""Fit and evaluate the frozen-feature, two-class solidity study with abstention."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import sklearn
import torch
from audit_scope_baseline import CALC_THRESHOLD, CLASSIFIER_SHA, PREDICTION_SHAS, load_rows
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from lungscope.data.detector_shards import sha256_file
from lungscope.data.splits import load_split
from lungscope.eval.cls_metrics import CLASS_NAMES, _iter_classifier_batches, summarize
from lungscope.settings import get_settings
from lungscope.weights.registry import load_weights


STUDY = "solidity-scope-frozen-features-v1"
VERSION = "teacher59-epoch03-val412-20261122"
METADATA_SHA_LF = "6c426709cee241fe3918d2b12a04731ed8ad9d9746c5ce87a85df608a63e2b03"
TABLE_SHA = "f2872e363f58446a1f6751b292709f4ba3728137bc0d12938616ab9fdbb57ba9"
ANNOTATION_SHA = "86aa40e62588c6a917f69de7dd88a22a4474dc74db1a502dfe04860036854671"
SEGMENTATION_SHA = "c0f7a5132f1cb7e0615604dbaeb0b63d5cbc12cd4ddf2df248a4771aa77b86d4"
SEED = 347
LABELS = (1, 2)
NAMES = {index: name for index, name in enumerate(CLASS_NAMES)}
INDICES = {name: index for index, name in NAMES.items()}


def input_identity():
    settings = get_settings()
    split_sha = {split: hashlib.sha256((settings.splits_dir / f"{split}.csv").read_bytes().replace(b"\r\n", b"\n"))
                 .hexdigest() for split in ("train", "val")}
    expected = {"train": "322914216413ea7db692b31a3390c75a43d18b0f682e054d2fc86177c1cb8586",
                "val": "df379e5e264f4d36611cc57d3cf16c2f48b67baf5ced0d1cc3a8005679fe0f21"}
    if split_sha != expected:
        raise ValueError("the original training or validation split has changed")
    return {"study": STUDY, "classifier_version": VERSION, "classifier_sha256": CLASSIFIER_SHA,
            "classifier_metadata_sha256_lf": METADATA_SHA_LF, "table_sha256": TABLE_SHA, "splits_sha256_lf": split_sha}


def extract_split(model, head, split, expected_count):
    rows, features, logits = [], [], []
    with torch.inference_mode():
        for step, crop in enumerate(_iter_classifier_batches(split), 1):
            image = torch.as_tensor(crop["image"], device="cuda", dtype=torch.float32)[None]
            if image.shape != (1, 2, 64, 64, 64):
                raise ValueError("classifier input shape differs from the registered recipe")
            feature = model(image)
            features.append(feature[0].cpu().numpy())
            logits.append(head(feature)[0].cpu().numpy())
            rows.append((crop["uid"], crop["patient"], str(crop["solidity"]), str(crop["calcification"])))
            if step % 128 == 0:
                print(f"SCOPE_FEATURES split={split} crops={step}/{expected_count}", flush=True)
    if len(rows) != expected_count:
        raise ValueError(f"expected {expected_count} original {split} classifier crops")
    cases = np.asarray(rows)
    order = np.argsort(cases[:, 0])
    return {"cases": cases[order], "features": np.asarray(features)[order], "logits": np.asarray(logits)[order]}


def extract(out):
    started = time.monotonic()
    settings = get_settings()
    identity = input_identity()
    metadata_file = settings.weights_dir / "classifier" / f"{VERSION}.json"
    metadata = metadata_file.read_bytes().replace(b"\r\n", b"\n")
    manifest = json.loads((settings.weights_dir / "MANIFEST.json").read_bytes())
    entry = manifest["classifier"]["versions"][VERSION]
    if (hashlib.sha256(metadata).hexdigest() != METADATA_SHA_LF or sha256_file(settings.data_dir / "nodules.parquet") != TABLE_SHA
        or entry.get("sha256") != CLASSIFIER_SHA or entry["thresholds"]["calcification"] != CALC_THRESHOLD
        or any(entry.get(key) != value for key, value in json.loads(metadata).items())):
        raise ValueError("classifier registry or source nodule table differs from the frozen study")
    if not torch.cuda.is_available():
        raise RuntimeError("extracting the original CT features requires the guarded Colab GPU")
    model, _ = load_weights("classifier", version=VERSION)
    head = model.fc
    model.fc = torch.nn.Identity()
    model.cuda().eval()
    head.cuda().eval()
    if head.in_features != 512 or head.out_features != 4:
        raise ValueError("unexpected registered classifier head shape")
    arrays = {"identity": np.asarray(json.dumps(identity, sort_keys=True))}
    for split, count in (("train", 1976), ("val", 412)):
        values = extract_split(model, head, split, count)
        check_split(values, split, count)
        arrays.update({f"{split}_{key}": value for key, value in values.items()})
    arrays["elapsed_seconds"] = np.asarray(time.monotonic() - started)
    with out.open("xb") as output:
        np.savez_compressed(output, **arrays)
    print(f"SCOPE_FEATURES_COMPLETE {out} {sha256_file(out)} {float(arrays['elapsed_seconds']):.1f}s", flush=True)


def check_split(data, split, count):
    rows = data["cases"]
    patients = set(load_split(split).patient_id.astype(str))
    if (rows.shape != (count, 4) or len(set(rows[:, 0])) != count or list(rows[:, 0]) != sorted(rows[:, 0])
        or not set(rows[:, 1]) <= patients or data["features"].shape != (count, 512) or data["logits"].shape != (count, 4)
        or any(not np.isfinite(data[key]).all() for key in ("features", "logits"))):
        raise ValueError(f"classifier feature archive does not contain the expected original {split} cases")


def binary_head(features, labels):
    features = np.asarray(features, dtype=np.float64)
    estimator = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000,
                                                                  random_state=SEED))
    estimator.fit(features, labels)
    scaler, classifier = estimator.steps[0][1], estimator.steps[1][1]
    coefficients = classifier.coef_[0] / scaler.scale_
    intercept = float(classifier.intercept_[0] - coefficients @ scaler.mean_)
    weights = {"weight": coefficients.tolist(), "bias": intercept}
    if not np.allclose(linear_score(features, weights), estimator.decision_function(features), atol=1e-9, rtol=1e-9):
        raise ValueError("exported linear head does not reproduce the standardized estimator")
    return weights


def linear_score(features, head):
    return features @ np.asarray(head["weight"]) + head["bias"]


def fit_candidate(features, labels, patients):
    fit, calibration = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
                            .split(features, groups=patients))
    if set(patients[fit]) & set(patients[calibration]):
        raise ValueError("patients overlap between head fitting and threshold calibration")
    supported = fit[labels[fit] > 0]
    known = fit[labels[fit] >= 0]
    heads = {"supported_solidity": binary_head(features[supported], labels[supported] == 2),
             "support_gate": binary_head(features[known], labels[known] > 0)}
    scores = linear_score(features[calibration], heads["support_gate"])
    unsupported = np.sort(scores[labels[calibration] == 0])
    if (len(fit), len(calibration), len(set(patients[fit])), len(set(patients[calibration])),
        int(np.sum(labels[fit] == 0)), len(unsupported)) != (1581, 395, 502, 126, 139, 25):
        raise ValueError("the prespecified training and calibration inventories differ")
    threshold = float(unsupported[-3])
    shown = scores > threshold
    if (shown & (labels[calibration] == 0)).sum() > 2:
        raise ValueError("the calibrated rule exceeds its ground-glass pass limit")
    return {**heads, "support_threshold": threshold}, {"fit_crops": len(fit), "fit_patients": len(set(patients[fit])),
                "calibration_crops": len(calibration), "calibration_patients": len(set(patients[calibration])),
                "ground_glass_passes": int((shown & (labels[calibration] == 0)).sum()),
                "ground_glass_crops": len(unsupported), "coverage": coverage(labels[calibration], shown)}


def coverage(labels, shown):
    return {name: {"cases": int(np.sum(labels == idx)), "shown": int(np.sum((labels == idx) & shown)),
                   "withheld": int(np.sum((labels == idx) & ~shown))}
            for idx, name in (*NAMES.items(), (-1, "unresolved"))}


def agreement(labels, predictions):
    precision, recall, scores, counts = precision_recall_fscore_support(labels, predictions, labels=LABELS, zero_division=0)
    return {"macro_f1": float(scores.mean()), "classes": {NAMES[idx]: {"f1": float(f1), "precision": float(p),
                "recall": float(r), "cases": int(count)} for idx, f1, p, r, count in
            zip(LABELS, scores, precision, recall, counts, strict=True)}}


def paired_patient_interval(labels, first, second, patients):
    _, groups = np.unique(patients, return_inverse=True)
    n = groups.max() + 1
    rng = np.random.default_rng(SEED)
    samples = []
    for _ in range(2000):
        weights = np.bincount(rng.integers(n, size=n), minlength=n)[groups]
        scores = [f1_score(labels, pred, average="macro", labels=LABELS, sample_weight=weights, zero_division=0)
                  for pred in (first, second)]
        samples.append(scores[1] - scores[0])
    return np.quantile(samples, (0.025, 0.975)).tolist()


def write_json(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write("\n")


def evaluate(args):
    identity = input_identity()
    sources = {"features": args.features, "annotation": args.annotation, "segmentation": args.segmentation}
    digests = {name: sha256_file(path) for name, path in sources.items()}
    if digests != {"features": args.features_sha256, "annotation": ANNOTATION_SHA, "segmentation": SEGMENTATION_SHA}:
        raise ValueError("study feature or reference inputs differ")
    if "multireader_mask_support" not in json.loads(args.annotation.read_bytes())["reduced_scope_trial_supported_by"]:
        raise ValueError("the frozen ground-glass audit did not trigger the reduced-scope study")
    with np.load(args.features) as archive:
        if json.loads(archive["identity"].item()) != identity:
            raise ValueError("feature archive does not come from the registered classifier and frozen cohort")
        train, val = ({key: archive[f"{name}_{key}"] for key in ("cases", "features", "logits")} for name in ("train", "val"))
    check_split(train, "train", 1976)
    check_split(val, "val", 412)
    if set(train["cases"][:, 1]) & set(val["cases"][:, 1]):
        raise ValueError("classifier training and evaluation patients overlap")

    archived = load_rows(args.archived, PREDICTION_SHAS[0])
    uids, patients, solid, calcium = val["cases"].T
    for uid, patient, solidity, calcification in val["cases"]:
        row = archived[uid]
        if (row["patient_id"], row["solidity"], row["calcification"]) != (patient, solidity, calcification):
            raise ValueError("cached validation cases differ from the archived classifier evaluation")
    old_logits = np.asarray([archived[uid]["logits"] for uid in uids], dtype=np.float32)
    logits = val["logits"]
    old_calc, calc = (torch.from_numpy(x[:, 3]).sigmoid().numpy() for x in (old_logits, logits))
    calc_changed = (calc >= CALC_THRESHOLD) != (old_calc >= CALC_THRESHOLD)
    if not np.allclose(logits, old_logits, rtol=2e-4, atol=1e-3):
        raise ValueError("the registered classifier could not reproduce the archived logits within tolerance")

    train_labels = np.asarray([INDICES.get(label, -1) for label in train["cases"][:, 2]])
    heads, calibration = fit_candidate(train["features"], train_labels, train["cases"][:, 1])
    labels = np.asarray([INDICES.get(label, -1) for label in solid])
    baseline = old_logits[:, :3].argmax(axis=1)
    gate = linear_score(val["features"], heads["support_gate"])
    prediction = np.where(gate > heads["support_threshold"],
                          np.where(linear_score(val["features"], heads["supported_solidity"]) >= 0, 2, 1), -1)
    supported = labels > 0
    if tuple(int((labels == idx).sum()) for idx in (0, 1, 2, -1)) != (39, 32, 297, 44):
        raise ValueError("original validation solidity reference counts differ")
    baseline_stats, candidate_stats = [agreement(labels[supported], pred[supported]) for pred in (baseline, prediction)]
    interval = paired_patient_interval(labels[supported], baseline[supported], prediction[supported], patients[supported])
    baseline_coverage = coverage(labels, baseline > 0)
    candidate_coverage = coverage(labels, prediction > 0)
    criteria = {"positive_paired_lower_bound": interval[0] > 0,
                "at_least_300_supported_outputs": int((supported & (prediction > 0)).sum()) >= 300,
                "fewer_than_14_ground_glass_outputs": candidate_coverage["ggo"]["shown"] < 14,
                "fixed_calcification_decisions": not bool(calc_changed.any())}
    reference = json.loads(args.segmentation.read_bytes())
    calcium_metrics = summarize(torch.from_numpy(logits), solid.tolist(), calcium.tolist(), threshold=CALC_THRESHOLD)
    calcium_changes = [
        {"nodule_uid": str(uid), "archived_probability": float(old), "replay_probability": float(new)}
        for uid, old, new in zip(uids[calc_changed], old_calc[calc_changed], calc[calc_changed], strict=True)
    ]
    model = {**identity, "sklearn_version": sklearn.__version__, "threshold_seed": SEED, **heads,
             "supported_solidity_labels": [NAMES[i] for i in LABELS], "calcification_threshold": CALC_THRESHOLD}
    rows = [{"nodule_uid": str(uid), "patient_id": str(patient), "reference_solidity": NAMES.get(int(label)),
             "solidity": NAMES.get(int(pred)), "solidity_status": "available" if pred > 0 else "withheld",
             "calcification_probability": float(calc_prob), "calcification": bool(calc_prob >= CALC_THRESHOLD)}
            for uid, patient, label, pred, calc_prob in zip(uids, patients, labels, prediction, calc, strict=True)]
    args.out.mkdir(parents=True, exist_ok=False)
    model_path, case_path = args.out / "solidity-scope-heads.json", args.out / "solidity-scope-cases.json"
    write_json(model_path, model)
    write_json(case_path, rows)
    result = {**identity, "inputs_sha256": {**digests, "archived_classifier_cases": PREDICTION_SHAS[0]},
              "head_sha256": sha256_file(model_path), "case_sha256": sha256_file(case_path), "calibration": calibration,
              "validation_crops": len(labels), "supported_crops": int(supported.sum()),
              "supported_patients": len(set(patients[supported])), "baseline": baseline_stats, "candidate": candidate_stats,
              "macro_f1_delta": candidate_stats["macro_f1"] - baseline_stats["macro_f1"], "delta_ci95": interval,
              "coverage": {"baseline": baseline_coverage, "candidate": candidate_coverage},
              "calcification": {key: value for key, value in calcium_metrics.items()
                                if key.startswith("calc_") or key in {"calibration_error", "n_calcification"}},
              "max_absolute_registered_logit_difference": float(np.abs(logits - old_logits).max()),
              "calcification_decision_changes": calcium_changes,
              "criteria": criteria, "passed_candidate_comparison": all(criteria.values()),
              "segmentation_reference": {"segmenter_weights_sha256": reference["segmenter_weights_sha256"],
                                         "same_supported_cohort": reference["known_solid_and_part_solid"],
                                         "full_original_validation": reference["original_segmentation"]}}
    report = args.out / "solidity-scope-report.json"
    write_json(report, result)
    print(f"SCOPE_EVALUATION {report} {sha256_file(report)} passed={result['passed_candidate_comparison']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    extracting = subparsers.add_parser("extract")
    extracting.add_argument("--out", type=Path, required=True)
    evaluating = subparsers.add_parser("evaluate")
    evaluating.add_argument("features", type=Path)
    evaluating.add_argument("features_sha256")
    for name in ("archived", "annotation", "segmentation"):
        evaluating.add_argument(name, type=Path)
    evaluating.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "extract":
        extract(args.out)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
