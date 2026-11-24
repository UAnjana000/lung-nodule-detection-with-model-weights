"""Bound the value of a train-fitted cutoff for frozen SegResNet checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from audit_scope_baseline import PREDICTION_SHAS, SEGMENTER_SHA, load_rows
from compare_nodule_validation import compare
from prepare_segmenter_reader_study import TABLE_SHA

from lungscope.data.detector_shards import sha256_file
from lungscope.eval.seg_metrics import load_segmenter_config, pair_metrics, window_unit
from lungscope.models.segmenter import build_segmenter
from lungscope.preprocess.pipeline import load_nodules
from lungscope.settings import get_settings
from lungscope.train.nodule_data import load_nodule_record, nodule_records


CUTOFFS = np.asarray((.20, .30, .35, .40, .45, .50, .55, .60, .65, .70, .75, .80, .90), dtype=np.float32)
STANDARD = 5
SEED = 353
OFFSETS = (0, 5)
ROSTER_SHA = "6d8883cad8d1049b231509f99459991d77115aa722d1b4829d5d88e3ffa441e6"
SOURCE_WEIGHTS = {
    SEGMENTER_SHA: PREDICTION_SHAS[1:],
    "1846c5f91ee7d2502c1e9e207914540afaf77468b71ca50e54c1cc0c5a82a35a": (
        "ce63055e295098287c63e44d44e54958b783cfcd12e66393e657197a82d96681",
        "b34bc0b7027da1e864c4f974bf401eb9fc120160b6d91318189873645f8257f4",
    ),
}


def freeze_training(records, diameter_by_uid):
    """Choose one crop per patient, starting with the largest size group."""
    size = ((10, np.inf, 32), (6, 10, 48), (0, 6, 48))
    pool = sorted(records, key=lambda row: row["uid"])
    rng = np.random.default_rng(SEED)
    used, result = set(), []
    for low, high, count in size:
        chosen = []
        for index in rng.permutation(len(pool)):
            row = pool[index]
            if row["patient"] in used or not low <= diameter_by_uid[row["uid"]] < high:
                continue
            chosen.append(row)
            used.add(row["patient"])
            if len(chosen) == count:
                break
        if len(chosen) != count:
            raise ValueError("the original training set cannot supply the prespecified size strata")
        result.extend(chosen)
    return result


def threshold_curve(probabilities, truth):
    """Compute exact voxel overlaps at every inclusive cutoff in one histogram."""
    truth = np.asarray(truth, dtype=bool)
    if probabilities.shape != truth.shape or not np.isfinite(probabilities).all():
        raise ValueError("expected finite, aligned probabilities on the reference crop")
    bins = np.searchsorted(CUTOFFS, probabilities.ravel(), side="right")
    predicted = np.bincount(bins, minlength=len(CUTOFFS) + 1)[:0:-1].cumsum()[::-1]
    true_positive = np.bincount(bins[truth.ravel()], minlength=len(CUTOFFS) + 1)[:0:-1].cumsum()[::-1]
    foreground = int(truth.sum())
    divisor = predicted + foreground
    dice = np.divide(2 * true_positive, divisor, out=np.ones(len(CUTOFFS)), where=divisor > 0)
    volume = np.abs(predicted - foreground) / max(foreground, 1)
    return dice, volume


def choose_cutoff(curves):
    """Rank only train-fitted cutoffs satisfying the volume check at both offsets."""
    means = np.asarray(curves).mean(axis=0)
    dice, volume = means[:, 0], means[:, 1]
    eligible = np.flatnonzero((volume <= volume[:, [STANDARD]]).all(axis=0))
    selected = min(eligible, key=lambda index: (-dice[:, index].mean(), abs(index - STANDARD), index))
    return int(selected), {"dice_at_both_offsets": dice.tolist(), "absolute_voxel_volume_error": volume.tolist()}


def infer_crop(model, case, shift):
    spacing = case["spacing_xyz"]
    if not np.allclose(spacing, (1.0, 1.0, 1.0), rtol=0, atol=1e-8):
        raise ValueError("expected the frozen 1 mm cache grid")
    starts = [(axis - 96) // 2 for axis in case["image"].shape]
    starts[2] += shift
    if any(a < 0 or a + 96 > n for a, n in zip(starts, case["image"].shape, strict=True)):
        raise ValueError("the challenge offset does not fit the original cached crop")
    box = tuple(slice(a, a + 96) for a in starts)
    image = window_unit(case["image"][box], -1000.0, 400.0)
    tensor = torch.as_tensor(image, device="cuda", dtype=torch.float32)[None, None]
    with torch.inference_mode():
        probabilities = model(tensor).sigmoid()[0, 0].cpu().numpy()
    return probabilities, case["mask"][box] != 0


def write_json(path, report):
    with path.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")


def audit_arm(weight, centered, shifted, train, validation, directory):
    digest = sha256_file(weight)
    if digest not in SOURCE_WEIGHTS:
        raise ValueError("this study requires a prespecified checkpoint with archived validation predictions")
    archived = [load_rows(path, expected) for path, expected in zip((centered, shifted), SOURCE_WEIGHTS[digest], strict=True)]
    ids = {row["uid"]: row["patient"] for row in validation}
    if any({uid: case["patient_id"] for uid, case in saved.items()} != ids for saved in archived):
        raise ValueError("the fixed comparison predictions identify a different original validation cohort")
    model = build_segmenter(load_segmenter_config()["arch_args"])
    payload = torch.load(weight, weights_only=True, map_location="cpu")
    model.load_state_dict(payload["state_dict"], strict=True)
    model.cuda().eval()

    train_curves = []
    for row in train:
        case = load_nodule_record(row)
        train_curves.append([threshold_curve(*infer_crop(model, case, shift)) for shift in OFFSETS])
    chosen, tuning = choose_cutoff(train_curves)
    cutoff = float(CUTOFFS[chosen])
    print(f"SEGMENTER_OPERATING_POINT train_selected={cutoff:.2f} weights={digest}", flush=True)

    baseline, adjusted, val_curves = [], [], []
    centre_scores = ((STANDARD, baseline),) if chosen == STANDARD else ((STANDARD, baseline), (chosen, adjusted))
    for index, row in enumerate(validation, 1):
        case = load_nodule_record(row)
        case_curves = []
        for shift in OFFSETS:
            probability, truth = infer_crop(model, case, shift)
            case_curves.append(threshold_curve(probability, truth)[0])
            if shift == 0:
                for level, results in centre_scores:
                    metrics = pair_metrics(probability >= CUTOFFS[level], truth, case["spacing_xyz"],
                                           case.get("origin_xyz", (0.0, 0.0, 0.0)))
                    results.append({**metrics, "nodule_uid": row["uid"], "patient_id": row["patient"]})
        val_curves.append(case_curves)
        if index % 64 == 0:
            print(f"SEGMENTER_OPERATING_POINT val_crops={index}/412 weights={digest[:12]}", flush=True)

    curves = np.asarray(val_curves)
    base_mean = curves[:, :, STANDARD].mean(axis=0)
    frozen_mean = np.asarray([np.mean([row["dice"] for row in scores.values()]) for scores in archived])
    if np.max(np.abs(base_mean - frozen_mean)) > .002:
        raise ValueError("the current standard-cutoff replay has drifted from its archived validation baseline")
    directory.mkdir()
    paths = (directory / "standard-cases.json", directory / "train-selected-cases.json")
    for score_file, rows in zip(paths, (baseline, baseline if chosen == STANDARD else adjusted), strict=True):
        write_json(score_file, rows)
    paired = compare("segmenter", *paths)
    selected = curves[:, :, chosen].mean(axis=0)
    shifted_drop = float(selected[0] - selected[1])
    metrics = paired["metrics"]
    return {"weights_sha256": digest, "archived_predictions_sha256": SOURCE_WEIGHTS[digest],
            "train_selected_cutoff": round(cutoff, 2), "train": tuning,
            "standard_validation_dice": base_mean.tolist(), "standard_replay_mean_dice_change": (base_mean - frozen_mean).tolist(),
            "train_selected_validation_dice": selected.tolist(), "train_selected_shift_drop": shifted_drop,
            "validation_per_crop_grid_oracle_dice": curves.max(axis=2).mean(axis=0).tolist(),
            "paired_centre_validation": paired,
            "qualifies_for_separate_phantom_check": bool(chosen != STANDARD and selected[0] >= 0.70 and shifted_drop <= 0.10
                and metrics["dice"]["delta_ci95"][0] > 0 and metrics["diameter_abs_mm"]["delta"] <= 0
                and metrics["volume_rel_pct"]["delta"] <= 0)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", nargs=4, action="append", required=True, metavar=("NAME", "WEIGHTS", "CENTER", "SHIFT5"))
    parser.add_argument("--training-roster", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if len({row[0] for row in args.arm}) != len(args.arm) or any(not re.fullmatch(r"[a-z0-9-]+", row[0]) for row in args.arm):
        raise ValueError("supply unique lowercase study arm names")
    if not torch.cuda.is_available():
        raise RuntimeError("run the forward passes on guarded Colab GPU compute")
    start = time.monotonic()
    settings = get_settings()
    table_path = settings.data_dir / "nodules.parquet"
    split_hashes = {split: hashlib.sha256((settings.splits_dir / f"{split}.csv").read_bytes().replace(b"\r\n", b"\n"))
                    .hexdigest() for split in ("train", "val")}
    if sha256_file(table_path) != TABLE_SHA or split_hashes != {
        "train": "322914216413ea7db692b31a3390c75a43d18b0f682e054d2fc86177c1cb8586",
        "val": "df379e5e264f4d36611cc57d3cf16c2f48b67baf5ced0d1cc3a8005679fe0f21",
    }:
        raise ValueError("the original training table or patient split has changed")
    table = load_nodules(table_path)
    diameter = dict(zip(table.nodule_uid.astype(str), table.diameter_mm, strict=True))
    training, validation = nodule_records("train"), nodule_records("val")
    if len(training) != 1976 or len(validation) != 412 or {r["patient"] for r in training} & {r["patient"] for r in validation}:
        raise ValueError("the expected original crop cohort differs")
    train = freeze_training(training, diameter)
    if sha256_file(args.training_roster) != ROSTER_SHA:
        raise ValueError("the prespecified 128-patient calibration roster has changed")
    frozen = json.loads(args.training_roster.read_bytes())["crops"]
    if [(row["uid"], row["patient"]) for row in frozen] != [(row["uid"], row["patient"]) for row in train]:
        raise ValueError("the restored training crops do not reproduce the prespecified roster")
    args.out.mkdir(parents=True, exist_ok=False)
    arms = {name: audit_arm(Path(weight), Path(center), Path(shift), train, validation, args.out / name)
            for name, weight, center, shift in args.arm}
    report = {"study": "segmenter-train-cutoff-diagnostic-v1", "seed": SEED, "nodule_table_sha256": TABLE_SHA,
              "split_sha256_lf": split_hashes, "training_roster_sha256": ROSTER_SHA, "offsets_mm": OFFSETS,
              "cutoffs": [round(float(level), 2) for level in CUTOFFS], "arms": arms,
              "torch": str(torch.__version__), "device": torch.cuda.get_device_name(0), "elapsed_seconds": time.monotonic() - start}
    receipt = args.out / "operating-point-audit.json"
    write_json(receipt, report)
    print(f"SEGMENTER_OPERATING_POINT_DONE {receipt} {sha256_file(receipt)}", flush=True)


if __name__ == "__main__":
    main()
