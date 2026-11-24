"""Compare retained, all-reader, and forest predictions on the exact remaining patients."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from compare_nodule_validation import compare

from lungscope.data.detector_shards import sha256_file
from lungscope.train.nodule_data import experimental_membership


def load_cases(path, remaining_patients):
    original = json.loads(path.read_bytes())
    rows = [row for row in original if row["patient_id"] in remaining_patients]
    if len(rows) != 329 or len({row["nodule_uid"] for row in rows}) != 329:
        raise ValueError(f"expected all 329 unique common validation cases in {path}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-directory", type=Path, default=Path("splits/step10-reader-expanded-v1"))
    parser.add_argument("--arm", action="append", nargs=4, metavar=("NAME", "CENTER_CASES", "SHIFT_CASES", "MODEL_SHA256"),
                        required=True, help="pass one entry for each evaluated arm, starting with the retained model")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if len(args.arm) < 2 or len({row[0] for row in args.arm}) != len(args.arm):
        raise ValueError("supply at least two uniquely named arms")
    if any(not re.fullmatch(r"[a-z0-9][a-z0-9-]*", row[0]) or not re.fullmatch(r"[0-9a-f]{64}", row[3])
           for row in args.arm):
        raise ValueError("arm names and model SHA-256 values must be lowercase")
    patients = experimental_membership(args.split_directory)["val"]
    args.out.mkdir(parents=True, exist_ok=False)
    arms, cohort_index = {}, None
    for name, normal, shifted, weight_sha in args.arm:
        case_sets, sources = {}, {}
        for kind, path in (("center", Path(normal)), ("shift5", Path(shifted))):
            rows = load_cases(path, patients)
            members = {item["nodule_uid"]: item["patient_id"] for item in rows}
            if cohort_index is None:
                cohort_index = members
            if members != cohort_index:
                raise ValueError(f"{name} {kind} cases are not the same validation patients and nodules")
            actual = args.out / f"{name}-{kind}-329.json"
            actual.write_text(json.dumps(rows, allow_nan=False) + "\n", encoding="utf-8")
            case_sets[kind] = actual
            sources[kind] = sha256_file(path)
        normal_cases = json.loads(case_sets["center"].read_bytes())
        shifted_cases = json.loads(case_sets["shift5"].read_bytes())
        mean_dice = float(np.mean([row["dice"] for row in normal_cases]))
        shifted_dice = float(np.mean([row["dice"] for row in shifted_cases]))
        arms[name] = {"model_sha256": weight_sha, "case_sha256": {key: sha256_file(path) for key, path in case_sets.items()},
                      "source_case_sha256": sources, "center_dice": mean_dice, "shift5_dice": shifted_dice,
                      "shift5_drop": mean_dice - shifted_dice, "center_file": case_sets["center"].name}

    names = list(arms)
    comparisons = [(names[0], name) for name in names[1:]]
    for prefix in ("all-readers", "majority-forest"):
        pair = (f"{prefix}-original", f"{prefix}-expanded")
        if set(pair) <= arms.keys():
            comparisons.append(pair)
    results = {"cohort": args.split_directory.name, "n_nodules": len(cohort_index),
               "n_patients_with_crops": len(set(cohort_index.values())), "arms": arms, "paired": {}}
    for first, second in comparisons:
        left, right = [args.out / arms[name]["center_file"] for name in (first, second)]
        comparison = compare("segmenter", left, right)
        comparison["shift5_dice_delta"] = arms[second]["shift5_dice"] - arms[first]["shift5_dice"]
        results["paired"][f"{second}_minus_{first}"] = comparison
    report = args.out / "reader-study-paired.json"
    report.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"READER_STUDY_PAIRED {report} {sha256_file(report)}", flush=True)


if __name__ == "__main__":
    main()
