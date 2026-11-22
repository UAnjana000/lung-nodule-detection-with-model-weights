"""Run one explicitly named Step 10 or 11 experiment and evaluate its best checkpoint."""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path

import torch

from lungscope.data.detector_shards import sha256_file
from lungscope.eval.cls_metrics import evaluate_classifier
from lungscope.eval.seg_metrics import evaluate_segmenter
from lungscope.models.classifier import build_classifier
from lungscope.models.segmenter import build_segmenter
from lungscope.settings import get_settings
from lungscope.train import classifier, segmenter
from lungscope.train.common import _rclone_copyto, load_yaml, training_device
from lungscope.train.nodule_data import classifier_input, load_nodule_record, nodule_records


def _serializable(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _serializable(element) for key, element in value.items()}
    if isinstance(value, list):
        return [_serializable(element) for element in value]
    return value


def evaluate_best(task, config, checkpoint):
    device = training_device(config)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if task == "segmenter":
        model = build_segmenter(config["arch_args"]).to(device)
        model.load_state_dict(state["state_dict"], strict=True)
        rows = nodule_records("val")
        start = time.perf_counter()
        options = {"input_size": config["input_size"], "window": config["window"]}
        normal = evaluate_segmenter(
            model, "val", cases=(load_nodule_record(row) for row in rows), **options,
        )
        shifted = evaluate_segmenter(
            model, "val", cases=(load_nodule_record(row) for row in rows),
            shift_mm=5.0, dice_only=True, **options,
        )
        metrics = {**normal, "shift_5mm_dice": shifted["dice"], "shift_5mm_dice_drop": normal["dice"] - shifted["dice"]}
    else:
        model = build_classifier(config["arch_args"]).to(device)
        model.load_state_dict(state["state_dict"], strict=True)
        rows = nodule_records("val")
        start = time.perf_counter()
        metrics = evaluate_classifier(model, "val", batches=(
            {**row, "image": classifier_input(load_nodule_record(row)["image"],
                                              config["windows"], config["input_size"])}
            for row in rows
        ), threshold=None)
    return {
        "run_name": config["run_name"], "recipe": config["recipe"], "offline": config["use_offline_aug"],
        "checkpoint_sha256": sha256_file(checkpoint), "checkpoint_bytes": checkpoint.stat().st_size,
        "selected_epoch": state["metrics"]["epoch"], "selected_step": state["step"],
        "validation_seconds": time.perf_counter() - start, "metrics": _serializable(metrics),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("segmenter", "classifier"))
    parser.add_argument("--phase", choices=("overfit", "trial", "full"), required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--epochs", required=True, type=int)
    parser.add_argument("--updates-per-epoch", type=int)
    parser.add_argument("--stop-after-epoch", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--recipe", choices=("none", "mix"), default="none")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--lambda-ce", type=float, help="explicit CE weight for a distinct segmenter trial")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_name):
        raise ValueError("experiment run names need letters, digits, hyphens or underscores")
    cfg = {
        **load_yaml(Path(f"configs/{args.task}.yaml")), "run_name": args.run_name,
        "device": args.device, "seed": args.seed, "recipe": args.recipe, "use_offline_aug": args.offline,
        "epochs": args.epochs, "overfit": args.phase == "overfit", "amp": args.amp,
        "validate_every": 1, "patience": args.epochs if args.phase in {"overfit", "trial"} else 3,
    }
    if args.updates_per_epoch:
        cfg["updates_per_epoch"] = args.updates_per_epoch
    if args.lambda_ce is not None:
        if args.task != "segmenter" or args.lambda_ce <= 0:
            raise ValueError("--lambda-ce must be positive and applies to the segmenter")
        cfg["lambda_ce"] = args.lambda_ce
    directory = get_settings().runs_dir / args.run_name
    directory.mkdir(parents=True, exist_ok=True)
    config_path = directory / "experiment.json"
    if config_path.is_file() and json.loads(config_path.read_text(encoding="utf-8")) != cfg:
        raise ValueError(f"experiment {args.run_name} already has a different configuration")
    config_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    remote = f"gdrive:lungscope/runs/{args.task}/{args.run_name}"
    _rclone_copyto(config_path, f"{remote}/experiment.json")
    train = segmenter.train if args.task == "segmenter" else classifier.train
    started = time.perf_counter()
    result = train(cfg, resume=args.resume, stop_after_epoch=args.stop_after_epoch)
    checkpoint = directory / "best.pt"
    if args.phase == "overfit":
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        metrics = state["metrics"]["validation"]
        if args.task == "segmenter":
            passed = metrics["n"] == 8 and metrics["dice"] >= 0.90
        else:
            accuracy = sum(metrics["confusion_matrix"][i][i] for i in range(3)) / 16
            metrics["solidity_accuracy"] = accuracy
            passed = metrics["n_solidity"] == metrics["n_calcification"] == 16 and accuracy == metrics["calc_accuracy"] == 1
        report = {
            "passed": passed, "metrics": metrics, "steps": result["steps"], "run_name": args.run_name,
            "best_sha256": sha256_file(checkpoint), "elapsed_seconds": time.perf_counter() - started,
        }
    else:
        report = evaluate_best(args.task, cfg, checkpoint)
        report["elapsed_seconds"] = time.perf_counter() - started
        report["last_epoch"] = result["epoch"]
        report["last_step"] = result["steps"]
    receipt = directory / "evaluation.json"
    receipt.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _rclone_copyto(receipt, f"{remote}/evaluation.json")
    print("NODULE_EXPERIMENT " + json.dumps(report), flush=True)
    return 1 if report.get("passed") is False else 0


if __name__ == "__main__":
    raise SystemExit(main())
