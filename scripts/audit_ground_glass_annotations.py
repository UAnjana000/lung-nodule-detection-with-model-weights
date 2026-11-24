"""Measure reader support for ground-glass labels on frozen original validation crops."""

from __future__ import annotations

import argparse
import json
import sqlite3
from contextlib import closing
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from prepare_segmenter_reader_study import DATABASE_SHA, TABLE_SHA, load_masks

from lungscope.data.detector_shards import sha256_file
from lungscope.data.lidc import _solidity_of


ORIGINAL_CASE_SHA = "7c5ba016a770129717dc3ed6e37df8eca8112e0f0ce01bb50cb19516118ad793"
SEED = 331


def mean_or_none(values):
    return float(np.mean(values)) if values else None


def measure(row, record, textures):
    if record["patient_id"] != row.patient_id or record["source_split"] != "val":
        raise ValueError("reader data is outside the original validation cohort")
    categories, ordinal, drawn = [], [], []
    for index, session in enumerate(record["reader_sessions"]):
        ratings = [textures[identity] for identity, assigned in zip(
            record["reader_annotation_ids"], record["annotation_reader_sessions"], strict=True,
        ) if assigned == session and textures[identity] in (1, 2, 3, 4, 5)]
        if ratings:
            median = float(np.median(ratings))
            ordinal.append(median)
            category = _solidity_of(median)
            if category:
                categories.append(category)
        mask = (record["bits"] & (1 << index)) != 0
        if mask.any():
            drawn.append(mask)
    contour_dice = [float(2 * (first & second).sum() / (first.sum() + second.sum()))
                    for first, second in combinations(drawn, 2)]
    texture_agreement = [int(first == second) for first, second in combinations(categories, 2)]
    ordinal_agreement = [int(abs(first - second) <= 1) for first, second in combinations(ordinal, 2)]
    label = row.solidity if isinstance(row.solidity, str) else None
    return {"nodule_uid": row.nodule_uid, "patient": row.patient_id, "class": label,
            "diameter_mm": float(row.diameter_mm), "spacing_z_mm": float(row.spacing_z),
            "n_readers": len(record["reader_sessions"]), "n_nonempty_reader_masks": len(drawn),
            "n_valid_texture_ratings": len(ordinal), "n_resolved_texture_ratings": len(categories),
            "multireader_mask_support": int(len(drawn) >= 2), "contour_dice": mean_or_none(contour_dice),
            "texture_agreement": mean_or_none(texture_agreement), "ordinal_agreement": mean_or_none(ordinal_agreement),
            "contour_pairs": len(contour_dice), "texture_pairs": len(texture_agreement)}


def paired_deficit(ground, other, metric, match_count):
    """Positive differences mean lower support for the ground-glass case."""
    used_patients = set()
    matched = []
    rng = np.random.default_rng(SEED)
    for index in rng.permutation(len(ground)):
        case = ground[index]
        if case["patient"] in used_patients or case[metric] is None:
            continue
        candidates = []
        for control in other:
            if control["patient"] == case["patient"] or control["patient"] in used_patients or control[metric] is None:
                continue
            if match_count and control["n_readers"] != case["n_readers"]:
                continue
            log_distance = abs(np.log(control["diameter_mm"] / case["diameter_mm"]))
            spacing_distance = abs(control["spacing_z_mm"] - case["spacing_z_mm"])
            if log_distance <= 0.35 and spacing_distance <= 0.60:
                candidates.append((log_distance / 0.35 + spacing_distance / 0.60, control["nodule_uid"], control))
        if candidates:
            _, _, control = min(candidates)
            used_patients.update((case["patient"], control["patient"]))
            matched.append((case, control))
    differences = np.asarray([control[metric] - case[metric] for case, control in matched])
    low, high = None, None
    if len(differences):
        draws = rng.choice(differences, size=(4000, len(differences)), replace=True).mean(axis=1)
        low, high = np.quantile(draws, [0.025, 0.975]).tolist()
    return {"pairs": len(matched), "other_minus_ground_glass": mean_or_none(differences.tolist()),
            "paired_ci95": [low, high], "uids": [[a["nodule_uid"], b["nodule_uid"]] for a, b in matched]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reader_masks", type=Path)
    parser.add_argument("reader_masks_sha256")
    parser.add_argument("original_cases", type=Path)
    parser.add_argument("nodule_table", type=Path)
    parser.add_argument("annotation_database", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    paths = (args.reader_masks, args.original_cases, args.nodule_table, args.annotation_database)
    digests = tuple(sha256_file(path) for path in paths)
    if digests != (args.reader_masks_sha256, ORIGINAL_CASE_SHA, TABLE_SHA, DATABASE_SHA):
        raise ValueError("the frozen annotation audit inputs differ")
    original = {row["nodule_uid"]: row["patient_id"] for row in json.loads(args.original_cases.read_bytes())}
    identity, records = load_masks(args.reader_masks)
    if len(original) != 412 or not original.keys() <= records.keys() or not identity.get("xml_reader_sessions_sha256"):
        raise ValueError("expected the complete original scored validation cohort and XML reader IDs")
    annotation_ids = {a for uid in original for a in records[uid]["reader_annotation_ids"]}
    uri = args.annotation_database.resolve().as_uri() + "?mode=ro"
    placeholders = ",".join("?" for _ in annotation_ids)
    with closing(sqlite3.connect(uri, uri=True)) as database:
        values = database.execute(f"select id, texture from annotations where id in ({placeholders})", sorted(annotation_ids))
        textures = dict(values)
    if set(textures) != annotation_ids:
        raise ValueError("eligible annotation texture ratings are missing from the source table")
    table = pd.read_parquet(args.nodule_table, columns=["nodule_uid", "patient_id", "diameter_mm", "spacing_z", "solidity"],
                            filters=[("nodule_uid", "in", sorted(original))])
    if dict(zip(table.nodule_uid, table.patient_id, strict=True)) != original:
        raise ValueError("the frozen validation nodule IDs and patient membership differ")
    cases = [measure(row, records[row.nodule_uid], textures) for row in table.sort_values("nodule_uid").itertuples()]
    ground = [case for case in cases if case["class"] == "ggo"]
    other = [case for case in cases if case["class"] in ("solid", "part_solid")]
    if len(ground) != 39 or len(other) != 329:
        raise ValueError("the original solidity cohort counts changed")
    comparisons = {metric: paired_deficit(ground, other, metric, metric != "multireader_mask_support")
                   for metric in ("contour_dice", "texture_agreement", "multireader_mask_support")}
    thresholds = {"contour_dice": (0.10, 0.00), "texture_agreement": (0.10, 0.00),
                  "multireader_mask_support": (0.15, 0.05)}
    triggers = [metric for metric, result in comparisons.items() if result["pairs"] >= 12
                and result["other_minus_ground_glass"] >= thresholds[metric][0]
                and result["paired_ci95"][0] > thresholds[metric][1]]
    summaries = {}
    for name, group in (("ground_glass", ground), ("solid_or_part_solid", other)):
        summaries[name] = {"nodules": len(group), "patients": len({x["patient"] for x in group}),
                           "marked_readers": sum(x["n_readers"] for x in group),
                           "nonempty_reader_masks": sum(x["n_nonempty_reader_masks"] for x in group),
                           "valid_texture_ratings": sum(x["n_valid_texture_ratings"] for x in group),
                           "resolved_texture_categories": sum(x["n_resolved_texture_ratings"] for x in group),
                           "nodules_with_multireader_masks": sum(x["multireader_mask_support"] for x in group),
                           **{key: mean_or_none([x[key] for x in group if x[key] is not None])
                              for key in ("contour_dice", "texture_agreement", "ordinal_agreement")}}
    report = {"n_original_validation_crops": len(cases), "input_sha256": digests, "by_group": summaries,
              "matched_patient_deficits": comparisons, "evidence_thresholds": thresholds,
              "reduced_scope_trial_supported_by": triggers, "cases": cases}
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"GROUND_GLASS_ANNOTATION_AUDIT {args.out} {sha256_file(args.out)}", flush=True)


if __name__ == "__main__":
    main()
