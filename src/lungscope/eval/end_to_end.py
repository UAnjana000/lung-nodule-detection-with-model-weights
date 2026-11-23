"""Evaluate final case results with frozen splits and a durable held-out run receipt."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from lungscope.data.detector_shards import sha256_file
from lungscope.data.splits import assert_no_leakage, load_split, manifest_path, read_bundle_series
from lungscope.eval.froc import _closest_unused, _within_any, compute_froc
from lungscope.pipeline.infer import Pipeline, Result
from lungscope.preprocess.pipeline import load_nodules
from lungscope.settings import get_settings

SIZE_GROUPS = ("<6 mm", "6–10 mm", ">10 mm", "Unmeasured")
FAILURES = ("missed", "false_detection", "measurement_error", "characterization_error")


def _size(mm):
    if mm is None:
        return SIZE_GROUPS[3]
    return SIZE_GROUPS[0] if mm < 6 else SIZE_GROUPS[1] if mm <= 10 else SIZE_GROUPS[2]


def _truths(table):
    for row in table.itertuples(index=False):
        diameter = float(row.diameter_mm)
        centre = [float(row.center_x_mm), float(row.center_y_mm), float(row.center_z_mm)]
        if diameter <= 0 or not np.isfinite([*centre, diameter]).all():
            continue
        calcium = str(row.calcification).lower()
        yield {
            "series_uid": str(row.series_uid),
            "center_xyz": centre,
            "diameter_mm": diameter,
            "volume_mm3": float(row.volume_mm3),
            "n_readers": int(row.n_readers),
            "solidity": str(row.solidity).replace("_", "-"),
            "calcification": {"true": True, "1": True, "false": False, "0": False}.get(calcium),
        }


def aggregate_cases(cases: dict[str, Result], annotations) -> dict:
    """One-to-one matching uses the same radius and ignore policy as detector FROC."""
    groups = {name: {"truths": 0, **dict.fromkeys(FAILURES, 0)} for name in SIZE_GROUPS}
    truths, ignores = defaultdict(list), defaultdict(list)
    for row in annotations:
        uid = row["series_uid"]
        if uid not in cases:
            continue
        if row["n_readers"] >= 3:
            truths[uid].append(row)
            groups[_size(row["diameter_mm"])]["truths"] += 1
        elif row["n_readers"] >= 1:
            ignores[uid].append(row)
    predictions, matched, used = [], [], set()
    for uid, case in cases.items():
        ordered = sorted(case.nodules, key=lambda row: -row.detection_confidence)
        for result in ordered:
            point = np.asarray(result.detector_position_mm, dtype=float)
            predictions.append({"series_uid": uid, "center_xyz": point, "score": result.detection_confidence})
            index = _closest_unused(point, truths[uid], uid, used)
            if index is not None:
                used.add((uid, index))
                matched.append((result, truths[uid][index]))
            elif not _within_any(point, ignores[uid]):
                groups[_size(result.diameter_mean_mm)]["false_detection"] += 1
    for uid, rows in truths.items():
        for index, truth in enumerate(rows):
            if (uid, index) not in used:
                groups[_size(truth["diameter_mm"])]["missed"] += 1

    errors = {name: defaultdict(list) for name in ("all", *SIZE_GROUPS)}
    valid_solidity = ["ggo", "part-solid", "solid"]
    for result, truth in matched:
        group = _size(truth["diameter_mm"])
        centre = float(np.linalg.norm(np.asarray(result.position_mm) - truth["center_xyz"]))
        diameter = None if result.diameter_mean_mm is None else abs(result.diameter_mean_mm - truth["diameter_mm"])
        volume = None
        true_volume = truth["volume_mm3"]
        if result.volume_mm3 is not None and np.isfinite(true_volume) and true_volume > 0:
            volume = abs(result.volume_mm3 - true_volume) / true_volume * 100
        if diameter is None or diameter > 1.5 or (volume is not None and volume > 10):
            groups[group]["measurement_error"] += 1
        sols = (truth["solidity"], result.solidity) if truth["solidity"] in valid_solidity else None
        calcium = (truth["calcification"], result.calcification) if truth["calcification"] is not None else None
        if any(pair[0] != pair[1] for pair in (sols, calcium) if pair is not None):
            groups[group]["characterization_error"] += 1
        for name in ("all", group):
            unit = errors[name]
            for key, value in [("centre", centre), ("diameter", diameter), ("volume", volume),
                               ("solidity", sols), ("calcification", calcium)]:
                if value is not None:
                    unit[key].append(value)

    def summarize(rows):
        sol = rows["solidity"]
        calc = rows["calcification"]
        positive = [int(pred) for truth, pred in calc if truth]
        negative = [int(not pred) for truth, pred in calc if not truth]
        mean = lambda key: float(np.mean(rows[key])) if rows[key] else None
        return {
            "matches": len(rows["centre"]),
            "centre_mae_mm": mean("centre"),
            "diameter_mae_mm": mean("diameter"),
            "volume_relative_mae_pct": mean("volume"),
            "solidity_macro_f1": float(f1_score(*zip(*sol), labels=valid_solidity, average="macro",
                                                zero_division=0)) if sol else None,
            "calc_sensitivity": float(np.mean(positive)) if positive else None,
            "calc_specificity": float(np.mean(negative)) if negative else None,
            "n_diameter": len(rows["diameter"]), "n_volume": len(rows["volume"]),
            "n_solidity": len(sol), "n_calcification": len(calc),
        }

    truth_rows = [row for rows in truths.values() for row in rows]
    ignore_rows = [row for rows in ignores.values() for row in rows]
    return {
        "detection": compute_froc(predictions, truth_rows, ignore_rows, scan_count=len(cases)),
        "matched": summarize(errors["all"]),
        "failures": {key: sum(group[key] for group in groups.values()) for key in FAILURES},
        "by_size": {name: {**groups[name], **summarize(errors[name])} for name in SIZE_GROUPS},
    }


def evaluate_pipeline(
    split: str, *, output: Path, max_scans: int | None = None, allow_test: bool = False,
    validation_receipt: Path | None = None, final_ledger: Path | None = None,
) -> dict:
    if split not in {"val", "test"}:
        raise ValueError("end-to-end evaluation supports validation and the final held-out run")
    if split == "test" and (
        not allow_test or validation_receipt is None or final_ledger is None or max_scans is not None
    ):
        raise PermissionError("final held-out evaluation requires full validation and a durable ledger")
    settings = get_settings()
    pipeline = Pipeline.load()
    scan_manifest = manifest_path()
    nodule_table = settings.data_dir / "nodules.parquet"
    source_root = Path(__file__).parents[1]
    identity = {
        "weights": {name: row["sha256"] for name, row in pipeline.entries.items()},
        "thresholds": {name: row.get("thresholds", {}) for name, row in pipeline.entries.items()},
        "preprocessing": {name: row["preprocessing"] for name, row in pipeline.entries.items()},
        "manifest_sha256": sha256_file(settings.weights_dir / "MANIFEST.json"),
        "evaluator_sha256": sha256_file(Path(__file__)),
        "pipeline_sha256": sha256_file(source_root / "pipeline" / "infer.py"),
        "runtime_source_sha256": {
            path.relative_to(source_root).as_posix(): sha256_file(path)
            for path in sorted(source_root.rglob("*.py"))
        },
        "validation_split_sha256": sha256_file(settings.splits_dir / "val.csv"),
        "input_manifest_sha256": sha256_file(scan_manifest),
        "nodule_table_sha256": sha256_file(nodule_table),
    }
    output = Path(output).resolve()
    identity_path = output / "evaluation_identity.json"
    if not identity_path.exists() and (output / "cases").exists():
        raise ValueError("refusing to reuse end-to-end cases without an evaluation identity")
    if split == "test":
        validation = json.loads(Path(validation_receipt).read_text(encoding="utf-8"))
        prerequisite = validation.get("acceptance", {})
        if (validation.get("split") != "val" or validation.get("max_scans") is not None
                or validation.get("identity") != identity or not all(
                    prerequisite.get(gate) is True for gate in ("phantom_geometry", "dicom_mhd_agreement", "validation_review")
                )):
            raise PermissionError("held-out evaluation is sealed until matching validation and phantom gates pass")
        receipt = {"run_id": output.name, "started_at": datetime.now(timezone.utc).isoformat(), "identity": identity}
        ledger = Path(final_ledger)
        ledger.mkdir(parents=True, exist_ok=True)
        with (ledger / "final-test-reservation.json").open("x", encoding="utf-8") as handle:
            json.dump(receipt, handle, indent=2)
        assert_no_leakage()
    patients = set(load_split(split, allow_test=allow_test)["patient_id"].astype(str))
    scans = pd.read_parquet(scan_manifest)
    selected = scans[scans.patient_id.astype(str).isin(patients) & scans.readable.fillna(False)].copy()
    selected = selected.sort_values(["patient_id", "series_uid", "format"]).drop_duplicates("series_uid")
    if max_scans is not None:
        selected = selected.head(max_scans)
    if selected.empty:
        raise RuntimeError(f"no readable {split} scans in the manifest")
    output.mkdir(parents=True, exist_ok=True)
    evaluation = {
        "split": split, "identity": identity, "max_scans": max_scans,
        "split_sha256": sha256_file(settings.splits_dir / f"{split}.csv"),
        "input_manifest_sha256": identity["input_manifest_sha256"], "run_id": output.name,
    }
    if identity_path.exists():
        if json.loads(identity_path.read_text(encoding="utf-8")) != evaluation:
            raise ValueError("refusing to resume a different end-to-end evaluation")
    else:
        with identity_path.open("x", encoding="utf-8") as handle:
            json.dump(evaluation, handle, indent=2)
            handle.write("\n")
    cases = {}
    for index, row in enumerate(selected.itertuples(index=False), 1):
        uid = str(row.series_uid)
        case_dir = output / "cases" / f"{index:04d}"
        saved = case_dir / "result.json"
        if saved.is_file():
            result = Result.model_validate_json(saved.read_bytes())
            if result.weights_sha256 != identity["weights"]:
                raise ValueError("saved case used different weights")
        else:
            result = pipeline.analyze_scan(row.path, case_dir)
        cases[uid] = result
        print(f"PIPELINE_CASE {split} {index}/{len(selected)} findings={len(result.nodules)}", flush=True)
    nodules = load_nodules(nodule_table)
    report = {**evaluation, **aggregate_cases(cases, _truths(nodules[nodules.series_uid.astype(str).isin(cases)]))}
    report["scan_count"] = len(cases)
    report["patient_count"] = int(selected.patient_id.nunique())
    if split == "test":
        report["bundle_pretraining_series_count"] = len(read_bundle_series())
        report["bundle_pretraining_patient_overlap"] = 0
    (output / "evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("val", "test"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-scans", type=int)
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--validation-receipt", type=Path)
    parser.add_argument("--final-ledger", type=Path)
    args = parser.parse_args(argv)
    evaluate_pipeline(
        args.split, output=args.output, max_scans=args.max_scans, allow_test=args.allow_test,
        validation_receipt=args.validation_receipt, final_ledger=args.final_ledger,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
