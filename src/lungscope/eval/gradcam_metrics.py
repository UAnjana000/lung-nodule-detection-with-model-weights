"""Classifier CAM localization and trained-versus-random validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from lungscope.eval.seg_metrics import center_crop, window_unit
from lungscope.explain.gradcam import TARGETS, cam_inside_mask_ratio, classifier_cams
from lungscope.measure.geometry import _largest_component
from lungscope.models.classifier import build_classifier
from lungscope.settings import get_settings
from lungscope.train.nodule_data import classifier_input, load_nodule_record, nodule_records
from lungscope.weights.registry import load_weights


def evaluate_gradcam(*, version="active", seed=17, device="cpu"):
    manifest = json.loads((get_settings().weights_dir / "MANIFEST.json").read_text(encoding="utf-8"))
    block = manifest["classifier"]
    version = block["active"] if version == "active" else version
    entry = block["versions"][version]
    model, preprocessing = load_weights("classifier", version)
    model.to(device).eval()
    segmentation = manifest.get("segmenter")
    segmenter = None
    if segmentation:
        segment_version = segmentation["active"]
        segment_entry = segmentation["versions"][segment_version]
        segmenter, segment_pre = load_weights("segmenter", segment_version)
        segmenter.to(device).eval()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        randomized = build_classifier(entry["architecture"]["arch_args"]).to(device).eval()
    records = nodule_records("val")
    if len(records) < 100:
        raise ValueError("Grad-CAM validation requires 100 distinct nodules")
    selected = np.random.default_rng(seed).choice(len(records), 100, replace=False)
    scores = []
    for offset, index in enumerate(selected):
        record = records[index]
        case = load_nodule_record(record)
        spacing = np.asarray(case["spacing_xyz"])
        mask = center_crop(case["mask"], 64)
        if not mask.any():
            raise ValueError(f"validation mask absent from classifier crop: {record['uid']}")
        inputs = classifier_input(case["image"], preprocessing["windows"], 64)
        if offset == 0:
            logits, maps = classifier_cams(model, inputs)
            target = int(logits[0, :3].argmax())
            cam = maps[TARGETS[target]]
            _, random_maps = classifier_cams(randomized, inputs, [target])
            random_cam = random_maps[TARGETS[target]]
            correlation = (float(np.corrcoef(cam.ravel(), random_cam.ravel())[0, 1])
                           if np.ptp(cam) and np.ptp(random_cam) else None)
            target_specific = any(not np.array_equal(cam, other) for name, other in maps.items()
                                  if name != TARGETS[target])
            valid_targets = all(array.shape == (64, 64, 64) and bool(np.isfinite(array).all())
                                and float(array.min()) >= 0 and np.ptp(array) > 0 and float(array.max()) <= 1
                                for array in maps.values())
        else:
            _, maps = classifier_cams(model, inputs, None)
            cam = next(iter(maps.values()))
        reference_ratio = cam_inside_mask_ratio(cam, mask, spacing)
        ratio = reference_ratio
        if segmenter is not None:
            image = center_crop(case["image"], int(segment_pre["input_size"]))
            data = torch.as_tensor(window_unit(image, *segment_pre["window"]), device=device)[None, None]
            threshold = float(segment_entry.get("thresholds", {}).get("mask", 0.5))
            with torch.inference_mode():
                prediction = segmenter(data).sigmoid()[0, 0].cpu().numpy() >= threshold
            component = _largest_component(prediction)
            clipped = center_crop(component, 64) if component is not None else np.zeros_like(mask)
            ratio = cam_inside_mask_ratio(cam, clipped, spacing)
        # A constant map does not localize a peak.
        peak = np.unravel_index(cam.argmax(), cam.shape) if np.ptp(cam) else None
        centre = np.argwhere(mask).mean(axis=0)
        distance = float(np.linalg.norm((np.asarray(peak) - centre) * spacing[::-1])) if peak is not None else None
        scores.append({
            "nodule_uid": record["uid"], "patient_id": record["patient"],
            "target": TARGETS[target] if offset == 0 else next(iter(maps)),
            "inside_dilated_mask_ratio": ratio, "inside_dilated_annotation_ratio": reference_ratio,
            "peak_distance_mm": distance,
        })
    return {
        "weights_sha256": entry["sha256"], "version": version, "seed": seed,
        "mask_source": "segmenter" if segmenter is not None else "annotation",
        "segmenter_sha256": segment_entry["sha256"] if segmenter is not None else None,
        "n": len(scores), "patients": len({row["patient_id"] for row in scores}),
        "valid_four_target_maps_on_first_case": bool(valid_targets), "target_specific_on_first_case": target_specific,
        "randomized_weight_correlation": correlation,
        "randomization_gate": correlation is not None and correlation < 0.9,
        "median_cam_inside_mask_ratio": float(np.median([row["inside_dilated_mask_ratio"] for row in scores])),
        "median_cam_inside_annotation_ratio": float(np.median([row["inside_dilated_annotation_ratio"] for row in scores])),
        "nonconstant_predicted_class_maps": sum(row["peak_distance_mm"] is not None for row in scores),
        "peak_within_10_mm_share": float(np.mean([row["peak_distance_mm"] is not None
                                                 and row["peak_distance_mm"] <= 10 for row in scores])),
        "cases": scores,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--version", default="active")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate_gradcam(version=args.version, device=args.device)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({key: val for key, val in report.items() if key != "cases"}), flush=True)


if __name__ == "__main__":
    main()
