"""Evaluate a fixed majority-vote forest and reader agreement on the Step 10 study split."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
from prepare_segmenter_reader_study import CARDINALITY, load_masks, publish
from scipy import ndimage
from sklearn.ensemble import RandomForestClassifier

from lungscope.data.detector_shards import sha256_file
from lungscope.eval.seg_metrics import pair_metrics, window_unit
from lungscope.settings import get_settings
from lungscope.train.nodule_data import load_nodule_record, nodule_records


INPUT_SIZE = 96
FIELD_SIZE = 48
WINDOW = (-1000.0, 400.0)
SEED = 317


def centre_slices(shape, size, offset=(0, 0, 0)):
    start = [(axis - size) // 2 + shift for axis, shift in zip(shape, offset, strict=True)]
    if any(origin < 0 or origin + size > axis for origin, axis in zip(start, shape, strict=True)):
        raise ValueError("a fixed study crop falls outside its cached CT field")
    return tuple(slice(origin, origin + size) for origin in start)


def feature_field(image):
    """CT-only features for the central field, using 8 mm of surrounding context."""
    context = window_unit(image[centre_slices(image.shape, 64)], *WINDOW)
    field = centre_slices(context.shape, FIELD_SIZE)
    axes = [np.arange(FIELD_SIZE, dtype=np.float32) - (FIELD_SIZE - 1) / 2] * 3
    zz, yy, xx = np.meshgrid(*axes, indexing="ij", sparse=True)
    distance = np.sqrt(zz**2 + yy**2 + xx**2)
    features = [context[field], distance]
    for width in (3, 7, 13):
        average = ndimage.uniform_filter(context, size=width)
        mean_square = ndimage.uniform_filter(np.square(context), size=width)
        variance = np.maximum(mean_square - np.square(average), 0.0)
        features.extend((average[field], np.sqrt(variance[field])))
    features.append(ndimage.gaussian_gradient_magnitude(context, sigma=1.0)[field])
    return np.stack(features, axis=-1).reshape(-1, len(features))


def reader_bits(case, record):
    if (case["uid"], case["patient"]) != (record["nodule_uid"], record["patient_id"]):
        raise ValueError("reader-mask identity differs from CT crop")
    array = np.zeros(case["mask"].shape, dtype=np.uint8)
    array.ravel()[record["positions"]] = record["annotation_bits"]
    if not np.array_equal(CARDINALITY[array] * 2 >= len(record["reader_annotation_ids"]), case["mask"]):
        raise ValueError("individual annotations do not reproduce the original binary reference")
    array.ravel()[record["positions"]] = record["bits"]
    return array


def majority_targets(bits, reader_count):
    votes_twice = CARDINALITY[bits] * 2
    return votes_twice > reader_count, votes_twice == reader_count


def sample_training(records, masks):
    features, labels = [], []
    ties, positive, negative, crop_count = 0, 0, 0, 0
    for index, row in enumerate(records):
        case = load_nodule_record(row)
        readers = masks[row["uid"]]
        packed = reader_bits(case, readers)
        uid_seed = int.from_bytes(hashlib.sha256(row["uid"].encode()).digest()[:8], "little")
        rng = np.random.default_rng([SEED, uid_seed])
        for offset in ((0, 0, 0), tuple(int(v) for v in rng.integers(-4, 5, size=3))):
            cube = centre_slices(case["image"].shape, INPUT_SIZE, offset)
            image = case["image"][cube]
            bits = packed[cube][centre_slices(image.shape, FIELD_SIZE)]
            majority, uncertain = majority_targets(bits, readers["n_readers"])
            matrix = feature_field(image)
            radius = matrix[:, 1]
            buckets = (np.flatnonzero(majority), np.flatnonzero(~majority.ravel() & ~uncertain.ravel() & (radius <= 12)),
                       np.flatnonzero(~majority.ravel() & ~uncertain.ravel() & (radius > 12)))
            samples = [rng.choice(bucket, min(n, len(bucket)), replace=False)
                       for bucket, n in zip(buckets, (64, 64, 24), strict=True)]
            selected = np.concatenate(samples)
            features.append(matrix[selected])
            labels.append(majority.ravel()[selected])
            ties += int(uncertain.sum())
            positive += len(samples[0])
            negative += len(samples[1]) + len(samples[2])
            crop_count += 1
        if (index + 1) % 128 == 0:
            print(f"FOREST_TRAIN_FEATURES nodules={index + 1}", flush=True)
    counts = {"training_nodules": len(records), "training_crops": crop_count, "positive_samples": positive,
              "negative_samples": negative, "excluded_tie_voxels": ties}
    return np.concatenate(features), np.concatenate(labels), counts


def predict(model, image):
    prediction = np.zeros(image.shape, dtype=bool)
    field = centre_slices(image.shape, FIELD_SIZE)
    prediction[field] = (model.predict_proba(feature_field(image))[:, 1] >= 0.50).reshape((FIELD_SIZE,) * 3)
    return prediction


def overlap(one, two):
    total = int(one.sum() + two.sum())
    return float(2 * (one & two).sum() / total) if total else 1.0


def agreement(pred, packed, record):
    readers = [(packed & (1 << i)) != 0 for i in range(record["n_readers"])]
    observed = [(session, mask) for session, mask in zip(record["reader_sessions"], readers, strict=True) if mask.any()]
    model_scores = [{"reader_session": uid, "dice": overlap(pred, mask)} for uid, mask in observed]
    reader_scores = [{"reader_sessions": [first_id, second_id], "dice": overlap(first, second)}
                     for i, (first_id, first) in enumerate(observed) for second_id, second in observed[i + 1:]]
    hard, tied = majority_targets(packed, record["n_readers"])
    return {"model_to_reader": model_scores, "reader_to_reader": reader_scores,
            "emptied_readers_on_grid": len(readers) - len(observed), "strict_dice_without_ties": overlap(pred & ~tied, hard),
            "tie_voxels": int(tied.sum())}


def score(records, masks, predict_mask, *, shift):
    rows = []
    for index, row in enumerate(records):
        case = load_nodule_record(row)
        reader_record = masks[row["uid"]]
        packed = reader_bits(case, reader_record)
        crop = centre_slices(case["image"].shape, INPUT_SIZE, (0, 0, shift))
        mask = predict_mask(case["image"][crop])
        scores = pair_metrics(mask, case["mask"][crop], case["spacing_xyz"], case.get("origin_xyz", (0, 0, 0)))
        scores.update(nodule_uid=row["uid"], patient_id=row["patient"], **agreement(mask, packed[crop], reader_record))
        rows.append(scores)
        if (index + 1) % 32 == 0:
            print(f"READER_VALIDATION shift={shift} nodules={index + 1}", flush=True)
    return rows


def summarize(rows):
    keys = ("dice", "hd95_mm", "diameter_abs_mm", "volume_rel_pct", "strict_dice_without_ties")
    output = {name: float(np.mean([row[name] for row in rows])) for name in keys}
    output.update(crops=len(rows), patients=len({row["patient_id"] for row in rows}),
                  emptied_readers_on_grid=sum(row["emptied_readers_on_grid"] for row in rows))
    for comparison in ("model_to_reader", "reader_to_reader"):
        by_patient = {}
        for row in rows:
            if row[comparison]:
                by_patient.setdefault(row["patient_id"], []).append(np.mean([pair["dice"] for pair in row[comparison]]))
        means = [np.mean(each) for each in by_patient.values()]
        rng = np.random.default_rng(SEED)
        draws = rng.choice(means, size=(2000, len(means)), replace=True).mean(axis=1) if means else []
        output[comparison] = {"patient_mean_dice": float(np.mean(means)) if means else None,
                              "patient_bootstrap_95ci": np.quantile(draws, [0.025, 0.975]).tolist() if means else None,
                              "patients": len(means), "pairs": sum(len(row[comparison]) for row in rows)}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("individual_masks", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("--cohort", choices=("original", "expanded"), required=True)
    parser.add_argument("--segmenter", nargs=2, metavar=("WEIGHTS", "SHA256"), help="score a strict-loaded SegResNet instead")
    args = parser.parse_args()
    if sha256_file(args.individual_masks) != args.sha256:
        raise ValueError("individual mask archive differs")
    identity, masks = load_masks(args.individual_masks)
    settings = get_settings()
    split = settings.splits_dir / "step10-reader-expanded-v1"
    if identity["split_sha256"] != {name: sha256_file(split / f"{name}.csv") for name in ("train", "val")}:
        raise ValueError("the versioned patient split differs from the mask provenance")
    ready = nodule_records("val", split_directory=split)
    if len(ready) != 329:
        raise ValueError("the reader study validation cohort changed")
    start = time.monotonic()
    work = settings.runs_dir / f"step10-reader-{args.cohort}"
    work.mkdir(parents=True, exist_ok=True)
    counts = None
    if args.segmenter is None:
        name = f"majority-forest-{args.cohort}"
        train = nodule_records("train", split_directory=split if args.cohort == "expanded" else None)
        if {row["patient"] for row in train} & {row["patient"] for row in ready}:
            raise ValueError("forest train and remaining validation patients overlap")
        x, y, counts = sample_training(train, masks)
        if not y.any() or y.all():
            raise ValueError("strict-majority sampling must provide positive and negative training voxels")
        model = RandomForestClassifier(n_estimators=64, max_depth=15, min_samples_leaf=12, max_samples=0.7,
                                       class_weight="balanced_subsample", n_jobs=2, random_state=SEED)
        model.fit(x, y)
        del x, y
        model_path = work / f"{name}.joblib"
        joblib.dump(model, model_path, compress=3)
        model_sha = publish(model_path)
        def predict_mask(image):
            return predict(model, image)
    else:
        import torch

        from lungscope.eval.seg_metrics import load_segmenter_config
        from lungscope.models.segmenter import build_segmenter

        source, model_sha = Path(args.segmenter[0]), args.segmenter[1]
        if sha256_file(source) != model_sha or not torch.cuda.is_available():
            raise ValueError("the SegResNet reader audit requires exact verified weights and Colab CUDA")
        name = f"segresnet-{args.cohort}-{model_sha[:12]}"
        model = build_segmenter(load_segmenter_config()["arch_args"]).cuda().eval()
        state = torch.load(source, weights_only=True, map_location="cpu")
        model.load_state_dict(state["state_dict"], strict=True)
        def predict_mask(image):
            with torch.inference_mode():
                values = torch.as_tensor(window_unit(image, *WINDOW), dtype=torch.float32, device="cuda")[None, None]
                return (model(values).sigmoid()[0, 0].cpu().numpy() >= 0.50)
    result = {"identity": identity, "individual_mask_sha256": args.sha256, "model_sha256": model_sha,
              "training_counts": counts, "cohort": args.cohort}
    for shift in (0, 5):
        rows = score(ready, masks, predict_mask, shift=shift)
        artifact = work / f"{name}-shift{shift}-cases.json"
        artifact.write_text(json.dumps(rows, allow_nan=False) + "\n", encoding="utf-8")
        result[f"shift{shift}"] = {**summarize(rows), "cases_sha256": publish(artifact)}
    result["shift5_dice_drop"] = result["shift0"]["dice"] - result["shift5"]["dice"]
    result["elapsed_seconds"] = time.monotonic() - start
    receipt = work / f"{name}-report.json"
    receipt.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    publish(receipt)


if __name__ == "__main__":
    main()
