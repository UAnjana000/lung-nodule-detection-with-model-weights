"""Re-score the matched detector predictions and bootstrap by validation patient."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from lungscope.data.detector_shards import sha256_file
from lungscope.eval.end_to_end import _truths
from lungscope.eval.froc import _closest_unused, _within_any, compute_froc


def _events(saved, truths, ignores, patient_by_scan, patients):
    index_by_patient = {patient: index for index, patient in enumerate(patients)}
    predictions = [row for uid in sorted(saved) for row in saved[uid]]
    used = set()
    events = []
    for row in sorted(predictions, key=lambda value: -value["score"]):
        uid = row["series_uid"]
        point = np.asarray(row["center_xyz"])
        matched = _closest_unused(point, truths[uid], uid, used)
        if matched is not None:
            used.add((uid, matched))
        elif _within_any(point, ignores[uid]):
            continue
        events.append((index_by_patient[patient_by_scan[uid]], matched is not None, row["score"]))
    if not events:
        return np.empty(0, dtype=int), np.empty(0, dtype=bool), np.empty(0, dtype=np.float64)
    patient_indices, is_tp, scores = np.asarray(events).T
    return patient_indices.astype(int), is_tp.astype(bool), scores


def _operating_point(events, patient_counts, max_false_positives, n_truth):
    indices, is_tp, scores = events
    patient_weights = patient_counts[indices]
    fp = np.cumsum(patient_weights * ~is_tp)
    tp = np.cumsum(patient_weights * is_tp)
    eligible = np.flatnonzero((fp <= max_false_positives) & (patient_weights > 0))
    return ((float(tp[eligible[-1]] / n_truth), float(scores[eligible[-1]])) if len(eligible) and n_truth
            else (0.0, None))


def compare(baseline, candidate, scans, nodules, replicates=2000):
    ids = [record["identity"] for record in (baseline, candidate)]
    if not all(ids[0][key] == ids[1][key] for key in ("split", "corpus_sha256", "preprocessing", "evaluator")):
        raise ValueError("candidate predictions were not made with the same cohort and evaluator")
    if ids[0]["split"] != "val" or ids[0]["weights_sha256"] == ids[1]["weights_sha256"]:
        raise ValueError("select two different checkpoints on validation")
    predictions = [record["predictions_by_scan"] for record in (baseline, candidate)]
    uids = set(predictions[0])
    if uids != set(predictions[1]) or len(uids) != 151:
        raise ValueError("predictions do not share the full 151-scan validation corpus")
    patient_by_scan = dict(zip(scans.series_uid.astype(str), scans.patient_id.astype(str)))
    patients = sorted({patient_by_scan[uid] for uid in uids})
    truths, ignores = defaultdict(list), defaultdict(list)
    for row in _truths(nodules[nodules.series_uid.astype(str).isin(uids)]):
        if row["n_readers"] >= 3:
            truths[row["series_uid"]].append(row)
        elif row["n_readers"]:
            ignores[row["series_uid"]].append(row)
    flat_truths = [row for rows in truths.values() for row in rows]
    flat_ignores = [row for rows in ignores.values() for row in rows]
    if len(flat_truths) != 212:
        raise ValueError(f"reconstructed annotation count does not match 212: {len(flat_truths)}")
    tables = [compute_froc([row for uid in sorted(saved) for row in saved[uid]], flat_truths, flat_ignores,
                           scan_count=len(uids)) for saved in predictions]
    events = [_events(saved, truths, ignores, patient_by_scan, patients) for saved in predictions]
    by_patient = {p: index for index, p in enumerate(patients)}
    scan_counts = np.bincount([by_patient[patient_by_scan[uid]] for uid in uids], minlength=len(patients))
    truth_counts = np.bincount([by_patient[patient_by_scan[row["series_uid"]]] for row in flat_truths],
                               minlength=len(patients))
    points = [_operating_point(event, np.ones(len(patients), dtype=int), len(uids), len(flat_truths)) for event in events]
    rng = np.random.default_rng(17)
    rates = tables[0]["fp_per_scan"]
    differences = []
    for _ in range(replicates):
        weights = np.bincount(rng.integers(len(patients), size=len(patients)), minlength=len(patients))
        scans_in_draw = int(weights @ scan_counts)
        truths_in_draw = int(weights @ truth_counts)
        deltas = []
        for rate in rates:
            limit = int(np.floor(rate * scans_in_draw + 1e-12))
            scores = [_operating_point(event, weights, limit, truths_in_draw)[0] for event in events]
            deltas.append(scores[1] - scores[0])
        differences.append(deltas)
    intervals = np.quantile(differences, [0.025, 0.975], axis=0).T.tolist()
    return {
        "baseline": tables[0], "candidate": tables[1], "validation_patients": len(patients),
        "prediction_identities": dict(zip(("baseline", "candidate"), ids)),
        "confidence_interval_95_candidate_minus_baseline": intervals[rates.index(1.0)],
        "confidence_intervals_95_by_fp_per_scan": dict(zip(rates, intervals)),
        "paired_patient_bootstraps": replicates, "seed": 17,
        "last_score_at_max_1fp_sensitivity": {"baseline": points[0][1], "candidate": points[1][1]},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--scans", type=Path, required=True)
    parser.add_argument("--nodules", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--receipts", type=Path, nargs=2, metavar=("BASELINE", "CANDIDATE"))
    args = parser.parse_args()
    paths = (args.baseline, args.candidate)
    roles = ("baseline", "candidate")
    records = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    result = compare(*records, pd.read_parquet(args.scans), pd.read_parquet(args.nodules))
    result["prediction_sha256"] = {role: sha256_file(path) for role, path in zip(roles, paths)}
    if args.receipts:
        result["verified_receipt_sha256"] = {}
        for role, record, path in zip(roles, records, args.receipts):
            receipt = json.loads(path.read_text(encoding="utf-8"))
            identity = record["identity"]
            evaluation_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
            keys = ("fp_per_scan", "sensitivity", "n_scans", "n_truths", "n_predictions")
            if (receipt["evaluation_id"] != evaluation_id or receipt["identity"] != identity
                    or any(receipt[key] != result[role][key] for key in keys)):
                raise ValueError(f"{role} receipt disagrees with the reproduced FROC calculation")
            result["verified_receipt_sha256"][role] = sha256_file(path)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
