"""Compare retained, all-reader, and forest predictions on the exact remaining patients."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from audit_ground_glass_annotations import ORIGINAL_CASE_SHA
from compare_nodule_validation import compare
from prepare_segmenter_reader_study import SESSION_MAP_SHA

from lungscope.data.detector_shards import sha256_file
from lungscope.data.splits import load_split
from lungscope.settings import get_settings
from lungscope.train.nodule_data import experimental_membership


def split_receipt(directory, members):
    provenance_path = directory / "provenance.json"
    provenance = json.loads(provenance_path.read_bytes())
    original_dir = get_settings().splits_dir
    original = {name: set(load_split(name).patient_id.astype(str)) for name in ("train", "val")}
    for phase, location in (("original", original_dir), ("experimental", directory)):
        hashes = {name: hashlib.sha256((location / f"{name}.csv").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                  for name in ("train", "val")}
        if hashes != provenance[f"{phase}_sha256_lf"]:
            raise ValueError(f"the {phase} patient split differs from its recorded provenance")
    moved = original["val"] - members["val"]
    if provenance["transfer_count"] != len(moved) or set(provenance["moved_patients"]) != moved:
        raise ValueError("the recorded patient transfers differ from the study split")
    return {"original_allocated_patients": {name: len(ids) for name, ids in original.items()},
            "expanded_allocated_patients": {name: len(ids) for name, ids in members.items()},
            "transferred_patients": len(moved), "provenance_sha256": sha256_file(provenance_path),
            "expanded_sha256_lf": provenance["experimental_sha256_lf"]}


def load_cases(path, remaining_patients):
    original = json.loads(path.read_bytes())
    rows = [row for row in original if row["patient_id"] in remaining_patients]
    if len(rows) != 329 or len({row["nodule_uid"] for row in rows}) != 329:
        raise ValueError(f"expected all 329 unique common validation cases in {path}")
    return rows


def reader_report(path, weight_sha, source_digests, expected_split_hashes):
    report = json.loads(path.read_bytes())
    identity = report["identity"]
    input_sha = report["individual_mask_sha256"]
    if (report["model_sha256"] != weight_sha or not re.fullmatch(r"[0-9a-f]{64}", input_sha)
        or identity["split_sha256"] != expected_split_hashes or identity.get("xml_reader_sessions_sha256") != SESSION_MAP_SHA
        or report["shift0"]["cases_sha256"] != source_digests["center"]
        or report["shift5"]["cases_sha256"] != source_digests["shift5"]):
        raise ValueError(f"reader report input or prediction identity differs for {path}")
    metrics = ("model_to_reader", "reader_to_reader", "strict_dice_without_ties", "emptied_readers_on_grid")
    details = {"receipt_sha256": sha256_file(path), "cohort": report["cohort"],
               "training_counts": report["training_counts"], "individual_mask_sha256": input_sha,
               "shift0": {key: report["shift0"][key] for key in metrics},
               "shift5": {key: report["shift5"][key] for key in metrics}}
    return details, (input_sha, identity)


def reader_reference(rows):
    return {row["nodule_uid"]: (row["reader_to_reader"], row["emptied_readers_on_grid"], row["tie_voxels"],
                               [pair["reader_session"] for pair in row["model_to_reader"]])
            for row in rows}


def paired_reader_delta(first, second):
    """Paired change in the audit's patient-mean model-to-reader Dice."""
    second_by_uid = {row["nodule_uid"]: row for row in second}
    patients = {}
    for row in first:
        scores = row["model_to_reader"]
        if not scores:
            continue
        successor = second_by_uid[row["nodule_uid"]]["model_to_reader"]
        differences = [right["dice"] - left["dice"] for left, right in zip(scores, successor, strict=True)]
        patients.setdefault(row["patient_id"], []).append(float(np.mean(differences)))
    changes = np.asarray([np.mean(patients[key]) for key in sorted(patients)])
    if not len(changes):
        return {"patients": 0, "delta": None, "delta_ci95": None}
    rng = np.random.default_rng(17)
    sampled = rng.choice(changes, size=(2000, len(changes)), replace=True).mean(axis=1)
    return {"patients": len(changes), "delta": float(changes.mean()),
            "delta_ci95": np.quantile(sampled, (0.025, 0.975)).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-directory", type=Path, default=Path("splits/step10-reader-expanded-v1"))
    parser.add_argument("--arm", action="append", nargs=4, metavar=("NAME", "CENTER_CASES", "SHIFT_CASES", "MODEL_SHA256"),
                        required=True, help="pass one entry for each evaluated arm, starting with the retained model")
    parser.add_argument("--frozen-cases", type=Path, help="verify against the archived 412-case validation file")
    parser.add_argument("--reader-report", action="append", nargs=2, metavar=("NAME", "REPORT"), default=[],
                        help="include model-versus-reader and reader-versus-reader metrics for a named arm")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if len(args.arm) < 2 or len({row[0] for row in args.arm}) != len(args.arm):
        raise ValueError("supply at least two uniquely named arms")
    if any(not re.fullmatch(r"[a-z0-9][a-z0-9-]*", row[0]) or not re.fullmatch(r"[0-9a-f]{64}", row[3])
           for row in args.arm):
        raise ValueError("arm names and model SHA-256 values must be lowercase")
    names = {row[0] for row in args.arm}
    report_paths = {name: Path(path) for name, path in args.reader_report}
    if len(report_paths) != len(args.reader_report) or not report_paths.keys() <= names:
        raise ValueError("each reader report must name a unique comparison arm")
    members = experimental_membership(args.split_directory)
    split = split_receipt(args.split_directory, members)
    patients = members["val"]
    cohort_index = None
    if args.frozen_cases:
        if sha256_file(args.frozen_cases) != ORIGINAL_CASE_SHA:
            raise ValueError("the archived 412-case validation file differs")
        cohort_index = {row["nodule_uid"]: row["patient_id"] for row in load_cases(args.frozen_cases, patients)}
    staged, arm_agreement, reference = {}, {}, None
    for name, normal, shifted, weight_sha in args.arm:
        case_rows, sources = {}, {}
        for kind, path in (("center", Path(normal)), ("shift5", Path(shifted))):
            rows = load_cases(path, patients)
            case_members = {item["nodule_uid"]: item["patient_id"] for item in rows}
            if cohort_index is None:
                cohort_index = case_members
            if case_members != cohort_index:
                raise ValueError(f"{name} {kind} cases are not the same validation patients and nodules")
            case_rows[kind] = rows
            sources[kind] = sha256_file(path)
        if name in report_paths:
            details, identity = reader_report(report_paths[name], weight_sha, sources, split["expanded_sha256_lf"])
            reader_inputs = (identity, {kind: reader_reference(rows) for kind, rows in case_rows.items()})
            if reference is None:
                reference = reader_inputs
            if reader_inputs != reference:
                raise ValueError(f"{name} uses different reader masks or case-level reader agreement")
            arm_agreement[name] = details
        staged[name] = (weight_sha, sources, case_rows)

    args.out.mkdir(parents=True, exist_ok=False)
    arms = {}
    for name, (weight_sha, sources, case_rows) in staged.items():
        case_sets = {}
        for kind, rows in case_rows.items():
            actual = args.out / f"{name}-{kind}-329.json"
            actual.write_text(json.dumps(rows, allow_nan=False) + "\n", encoding="utf-8")
            case_sets[kind] = actual
        mean_dice = float(np.mean([row["dice"] for row in case_rows["center"]]))
        shifted_dice = float(np.mean([row["dice"] for row in case_rows["shift5"]]))
        arms[name] = {"model_sha256": weight_sha, "case_sha256": {key: sha256_file(path) for key, path in case_sets.items()},
                      "source_case_sha256": sources, "center_dice": mean_dice, "shift5_dice": shifted_dice,
                      "shift5_drop": mean_dice - shifted_dice, "center_file": case_sets["center"].name}
        if name in arm_agreement:
            arms[name]["reader_agreement"] = arm_agreement[name]

    names = list(arms)
    comparisons = [(names[0], name) for name in names[1:]]
    for prefix in ("all-readers", "majority-forest"):
        pair = (f"{prefix}-original", f"{prefix}-expanded")
        if set(pair) <= arms.keys():
            comparisons.append(pair)
    results = {"cohort": args.split_directory.name, "split": split, "n_nodules": len(cohort_index),
               "frozen_original_cases_sha256": ORIGINAL_CASE_SHA if args.frozen_cases else None,
               "n_patients_with_crops": len(set(cohort_index.values())), "arms": arms, "paired": {}}
    for first, second in comparisons:
        left, right = [args.out / arms[name]["center_file"] for name in (first, second)]
        comparison = compare("segmenter", left, right)
        comparison["shift5_dice_delta"] = arms[second]["shift5_dice"] - arms[first]["shift5_dice"]
        if {first, second} <= arm_agreement.keys():
            first_cases, second_cases = staged[first][2], staged[second][2]
            comparison["paired_model_to_reader"] = {kind: paired_reader_delta(first_cases[kind], second_cases[kind])
                                                     for kind in ("center", "shift5")}
        results["paired"][f"{second}_minus_{first}"] = comparison
    report = args.out / "reader-study-paired.json"
    report.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"READER_STUDY_PAIRED {report} {sha256_file(report)}", flush=True)


if __name__ == "__main__":
    main()
