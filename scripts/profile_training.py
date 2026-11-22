"""Time real production-shaped training inputs and a durable checkpoint boundary."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from monai.losses import DiceCELoss

from lungscope.data.detector_shards import sha256_file
from lungscope.eval.seg_metrics import crop_with_jitter, window_unit
from lungscope.models.classifier import build_classifier
from lungscope.models.segmenter import build_segmenter
from lungscope.train.classifier import fit_training_labels, masked_loss
from lungscope.train.common import load_yaml, save_checkpoint, seed_training, update_parameters
from lungscope.train.detector import _training_example, _window_unit, detection_records
from lungscope.train.nodule_data import OnlineNoduleTransform, classifier_input, load_nodule_record, nodule_records


def detector_preparation(cache: Path, cfg: dict, count: int) -> list[dict]:
    records = list(detection_records(cache, "train"))
    ranked = sorted(
        records, key=lambda pair: (sum(box.get("n_readers", 3) >= 3 for box in pair[1]["boxes"]),
                                   pair[0].stat().st_size),
    )
    positives = [pair for pair in ranked if any(box.get("n_readers", 3) >= 3 for box in pair[1]["boxes"])]
    selected = [positives[i] for i in np.linspace(0, len(positives) - 1, count, dtype=int)]
    rows = []
    for path, meta in selected:
        boxes = [row["box"] for row in meta["boxes"] if row.get("n_readers", 3) >= 3]
        start = time.perf_counter()
        image = np.asarray(nib.load(str(path)).dataobj, dtype=np.float32)
        read = time.perf_counter()
        lo, hi = meta["window"]
        prepared = _window_unit(image, lo, hi)
        windowed = time.perf_counter()
        example = _training_example(prepared, boxes, cfg["patch_size"])
        cropped = time.perf_counter()
        # Window and crop commute for in-bounds voxels. Padding is normalized air.
        raw = _training_example(image, boxes, cfg["patch_size"])
        for axis, origin in enumerate(raw["origin"]):
            extent = min(image.shape[axis] - origin, raw["patch"].shape[axis])
            padding = [slice(None)] * 3
            padding[axis] = slice(extent, None)
            raw["patch"][tuple(padding)] = lo
        optimized = _window_unit(raw["patch"], lo, hi)
        if not np.array_equal(example["patch"], optimized) or not torch.equal(example["boxes"], raw["boxes"]):
            raise RuntimeError("crop-first operation changed detector input or targets")
        rows.append({
            "series_uid": meta["series_uid"], "shape": image.shape, "boxes": len(boxes),
            "retained": len(example["keep"]), "compressed_bytes": path.stat().st_size,
            "read_s": read - start, "window_s": windowed - read, "crop_s": cropped - windowed,
            "crop_then_window_s": time.perf_counter() - cropped, "arrays_equal": True,
        })
    return rows


def nodule_training(task, cfg, *, device, count, checkpoint: Path) -> dict:
    seed_training(17)
    records = nodule_records("train")
    if task == "classifier":
        records, _, weights, labels = fit_training_labels(records)
        model = build_classifier(cfg["arch_args"]).to(device)
    else:
        model = build_segmenter(cfg["arch_args"]).to(device)
        criterion = DiceCELoss(sigmoid=True)
        labels = None
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    amp = device.type == "cuda" and cfg.get("amp", False)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    transform = OnlineNoduleTransform(task, cfg["recipe"], 17)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    samples = [records[i] for i in np.linspace(0, len(records) - 1, count, dtype=int)]

    def stamp():
        if device.type == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter()

    model.train()
    timings = []
    step = 0
    for index, record in enumerate(samples):
        start = stamp()
        case = load_nodule_record(record)
        read = stamp()
        if task == "segmenter":
            image, mask = crop_with_jitter(case["image"], case["mask"], cfg["input_size"],
                                           cfg["jitter_mm"], 1.0, np.random.default_rng(index))
        else:
            image, mask = case["image"], case["mask"]
        cropped = stamp()
        image, mask = transform(image, mask, 1, index)
        if task == "segmenter":
            image = window_unit(image, *cfg["window"])[None]
        else:
            image = classifier_input(image, cfg["windows"], cfg["input_size"])
        prepared = stamp()
        x = torch.as_tensor(image, device=device)[None]
        if task == "segmenter":
            y = torch.as_tensor(mask.astype(np.float32), device=device)[None, None]
        transferred = stamp()
        with torch.autocast(device.type, enabled=amp):
            logits = model(x)
            loss = (criterion(logits.float(), y) if task == "segmenter" else
                    masked_loss(logits.float(), [record["solidity"]], [record["calcification"]], weights, cfg["lambda"]))
        forwarded = stamp()
        loss_value, applied = update_parameters(loss, optimizer, scaler, inspect=step == 0)
        end = stamp()
        step += int(applied)
        timings.append({
            "nodule_uid": record["uid"], "input_shape": tuple(x.shape), "input_dtype": str(x.dtype),
            "logits_dtype": str(logits.dtype), "split": "train", "device": str(device),
            "load_s": read - start, "crop_s": cropped - read, "augment_window_s": prepared - cropped,
            "transfer_s": transferred - prepared, "forward_s": forwarded - transferred,
            "backward_optimizer_s": end - forwarded, "loss": loss_value, "updated": applied,
        })
    if not step:
        raise RuntimeError("real training probe did not update model parameters")
    start = stamp()
    save_checkpoint(checkpoint, model, optimizer, step, {"loss": loss_value, "probe": True})
    save_elapsed = stamp() - start
    return {
        "task": task, "amp": amp, "retained_train_class_counts": labels, "probes": timings, "updates": step,
        "checkpoint_bytes": checkpoint.stat().st_size, "checkpoint_sha256": sha256_file(checkpoint),
        "local_save_s": save_elapsed,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("detector", "segmenter", "classifier"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--count", default=3, type=int)
    parser.add_argument("--amp", action="store_true")
    args = parser.parse_args(argv)
    cfg = load_yaml(Path(f"configs/{args.task}.yaml"))
    if args.amp:
        cfg["amp"] = True
    if args.task == "detector":
        report = detector_preparation(args.cache_dir, cfg, args.count)
    else:
        report = nodule_training(args.task, cfg, device=torch.device(args.device), count=args.count,
                                 checkpoint=args.output.with_suffix(".pt"))
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
