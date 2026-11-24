"""Run one explicitly named Step 10 or 11 experiment and evaluate its best checkpoint."""

from __future__ import annotations

import argparse
import json
import math
import platform
import re
import shutil
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

import torch

from lungscope.data.detector_shards import sha256_file
from lungscope.eval.seg_metrics import evaluate_segmenter
from lungscope.models.segmenter import build_segmenter
from lungscope.settings import get_settings
from lungscope.train import classifier, segmenter
from lungscope.train.common import _rclone_copyto, digest_object, load_yaml, training_device
from lungscope.train.nodule_data import load_nodule_record, nodule_records


def _serializable(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _serializable(element) for key, element in value.items()}
    if isinstance(value, list):
        return [_serializable(element) for element in value]
    return value


def record_execution_source(directory: Path, config_path: Path, remote: str, split_directory: Path | None = None) -> dict:
    """Preserve the actual source and dependency identity of each execution."""
    settings = get_settings()
    root = settings.repo_root
    files = [Path(__file__).resolve(), *sorted((root / "src" / "lungscope").rglob("*.py"))]
    files.extend(root / "configs" / f"{name}.yaml" for name in ("segmenter", "classifier", "augment", "preprocess"))
    commit = None
    if git := shutil.which("git"):
        result = subprocess.run([git, "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            commit = result.stdout.strip()
    source = {
        "repository_commit": commit,
        "source_files_sha256": {path.relative_to(root).as_posix(): sha256_file(path) for path in files},
        "python": platform.python_version(),
        "packages": {name: version(name) for name in ("torch", "monai", "numpy", "scipy", "scikit-learn")},
        "configuration_sha256": sha256_file(config_path),
        "cohort_sha256": {split: sha256_file((split_directory or settings.splits_dir) / f"{split}.csv")
                          for split in ("train", "val")},
    }
    receipt = directory / f"execution-source-{digest_object(source)}.json"
    receipt.write_text(json.dumps(source, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _rclone_copyto(receipt, f"{remote}/{receipt.name}")
    return {"file": receipt.name, "sha256": sha256_file(receipt)}


def evaluate_best(task, config, checkpoint, *, split_directory=None):
    device = training_device(config)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if task == "segmenter":
        model = build_segmenter(config["arch_args"]).to(device)
        model.load_state_dict(state["state_dict"], strict=True)
        rows = nodule_records("val", split_directory=split_directory)
        start = time.perf_counter()
        options = {"input_size": config["input_size"], "window": config["window"]}
        normal = evaluate_segmenter(
            model, "val", cases=(load_nodule_record(row) for row in rows), **options,
            scores_path=checkpoint.parent / "validation-cases.json",
        )
        shifted = evaluate_segmenter(
            model, "val", cases=(load_nodule_record(row) for row in rows),
            shift_mm=5.0, dice_only=True, **options,
            scores_path=checkpoint.parent / "validation-shift5-cases.json",
        )
        metrics = {**normal, "shift_5mm_dice": shifted["dice"], "shift_5mm_dice_drop": normal["dice"] - shifted["dice"]}
        validation_seconds = time.perf_counter() - start
    else:
        metrics = state["metrics"]["validation"]
        timing = checkpoint.parent / f"validation-epoch-{state['metrics']['epoch']:03d}.timing.json"
        validation_seconds = json.loads(timing.read_text(encoding="utf-8"))["seconds"] if timing.is_file() else None
    return {
        "run_name": config["run_name"], "recipe": config["recipe"], "offline": config["use_offline_aug"],
        "checkpoint_sha256": sha256_file(checkpoint), "checkpoint_bytes": checkpoint.stat().st_size,
        "selected_epoch": state["metrics"]["epoch"], "selected_step": state["step"],
        "validation_seconds": validation_seconds, "metrics": _serializable(metrics),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("segmenter", "classifier"))
    parser.add_argument("--phase", choices=("overfit", "trial", "full"), required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--epochs", required=True, type=int)
    parser.add_argument("--updates-per-epoch", type=int, help="sample draws per epoch")
    parser.add_argument("--gradient-accumulation", type=int, help="segmenter crops per effective optimizer step")
    parser.add_argument("--original-crop-fraction", type=float, help="segmenter draw fraction from original crops")
    parser.add_argument("--stop-after-epoch", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--recipe", choices=("none", "mix"), default="none")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--initialize-from", nargs=2, metavar=("CHECKPOINT", "SHA256"),
                        help="start a distinct full run from strict-loaded weights")
    parser.add_argument("--solidity-teacher", nargs=2, metavar=("TARGETS", "SHA256"),
                        help="use training-only soft solidity probabilities for a classifier experiment")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--lambda-ce", type=float, help="explicit CE weight for a distinct segmenter trial")
    parser.add_argument("--positive-weight", type=float, help="positive BCE weight for a distinct segmenter trial")
    parser.add_argument("--dice-squared", action="store_true", help="square the Dice denominator terms for a segmenter trial")
    parser.add_argument("--radial-jitter", action="store_true", help="bound segmenter crop jitter by its physical radius")
    parser.add_argument("--online-translation-max-vox", type=float, help="cap online segmenter translation in 1 mm voxels")
    parser.add_argument("--near-jitter", nargs=2, type=float, metavar=("RADIUS_MM", "FRACTION"),
                        help="use a smaller jitter radius for a fraction of segmenter draws")
    parser.add_argument("--foreground-prior", type=float, help="segmenter output bias initialization probability")
    parser.add_argument("--evaluation-normalization", choices=("running", "per_crop"))
    parser.add_argument("--pooled-feature-size", type=int, help="centered layer4 pooling width for a classifier trial")
    parser.add_argument("--focused-loss-size", type=int, help="segmenter experiment with a supplemental centre loss")
    parser.add_argument("--reader-votes", nargs=2, metavar=("TARGETS", "SHA256"),
                        help="add disagreement supervision to a full segmenter experiment")
    parser.add_argument("--split-directory", type=Path, help="versioned patient split for the full segmenter experiment")
    parser.add_argument("--cover-all-training", action="store_true",
                        help="use each original train crop before filling the matched update budget")
    parser.add_argument("--segmenter-filters", type=int, help="initial filter count for a SegResNet experiment")
    parser.add_argument("--balance-exponent", type=float, help="classifier weighting and sampling exponent")
    parser.add_argument("--learning-rate", type=float)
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
    if args.gradient_accumulation is not None:
        if args.task != "segmenter" or args.gradient_accumulation < 1:
            raise ValueError("gradient accumulation must be positive and applies to the segmenter")
        cfg["gradient_accumulation"] = args.gradient_accumulation
    if args.original_crop_fraction is not None:
        if args.task != "segmenter" or not args.offline or not 0 < args.original_crop_fraction < 1:
            raise ValueError("the original crop fraction requires a segmenter run with offline crops")
        cfg["original_crop_fraction"] = args.original_crop_fraction
    if args.lambda_ce is not None:
        if args.task != "segmenter" or args.lambda_ce <= 0:
            raise ValueError("--lambda-ce must be positive and applies to the segmenter")
        cfg["lambda_ce"] = args.lambda_ce
    if args.positive_weight is not None:
        if args.task != "segmenter" or not math.isfinite(args.positive_weight) or args.positive_weight <= 0:
            raise ValueError("--positive-weight must be finite, positive and segmenter-only")
        cfg["positive_weight"] = args.positive_weight
    if args.dice_squared:
        if args.task != "segmenter":
            raise ValueError("--dice-squared applies to the segmenter")
        cfg["dice_squared"] = True
    if args.radial_jitter:
        if args.task != "segmenter":
            raise ValueError("--radial-jitter applies to the segmenter")
        cfg["radial_jitter"] = True
    if args.online_translation_max_vox is not None:
        if args.task != "segmenter" or not math.isfinite(args.online_translation_max_vox):
            raise ValueError("the online translation cap must be finite and applies to the segmenter")
        cfg["online_translation_max_vox"] = args.online_translation_max_vox
    if args.near_jitter is not None:
        radius, fraction = args.near_jitter
        if (args.task != "segmenter" or args.phase == "overfit" or not args.radial_jitter
                or not 0 < radius < float(cfg["jitter_mm"]) or not 0 < fraction < 1):
            raise ValueError("--near-jitter requires a smaller radial segmenter radius and a fraction in (0, 1)")
        cfg["near_jitter"] = {"radius_mm": radius, "fraction": fraction}
    if args.foreground_prior is not None:
        if args.task != "segmenter" or not 0.0 < args.foreground_prior < 1.0:
            raise ValueError("--foreground-prior requires a segmenter probability in (0, 1)")
        cfg["foreground_prior"] = args.foreground_prior
    if args.segmenter_filters is not None:
        if args.task != "segmenter" or args.segmenter_filters < 8 or args.segmenter_filters % 8:
            raise ValueError("segmenter filters must be a positive multiple of its eight GroupNorm groups")
        cfg["arch_args"]["init_filters"] = args.segmenter_filters
    if args.evaluation_normalization is not None:
        if args.task != "classifier":
            raise ValueError("--evaluation-normalization applies to the classifier")
        cfg["arch_args"]["evaluation_normalization"] = args.evaluation_normalization
    if args.pooled_feature_size is not None:
        if args.task != "classifier" or not 1 <= args.pooled_feature_size <= 8:
            raise ValueError("--pooled-feature-size requires a classifier pooling width between one and eight")
        cfg["arch_args"]["pooled_feature_size"] = args.pooled_feature_size
    if args.focused_loss_size is not None:
        if args.task != "segmenter" or args.focused_loss_size <= 0:
            raise ValueError("--focused-loss-size requires a positive segmenter crop size")
        cfg["focused_loss_size"] = args.focused_loss_size
    if args.balance_exponent is not None:
        if args.task != "classifier" or not 0 < args.balance_exponent <= 1:
            raise ValueError("--balance-exponent applies to the classifier and must be in (0, 1]")
        cfg["balance_exponent"] = args.balance_exponent
    if args.learning_rate is not None:
        if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
            raise ValueError("--learning-rate must be finite and positive")
        cfg["lr"] = args.learning_rate
    training_options = {"resume": args.resume, "stop_after_epoch": args.stop_after_epoch}
    if args.initialize_from is not None:
        path, digest = args.initialize_from
        if args.phase != "full" or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("initial weights require a full experiment and a lowercase SHA-256")
        cfg["initial_checkpoint_sha256"] = digest
        if not args.resume:
            checkpoint = Path(path)
            if sha256_file(checkpoint) != digest:
                raise ValueError("initialization checkpoint does not match its SHA-256")
            training_options["initial_checkpoint"] = checkpoint
    if args.solidity_teacher is not None:
        target_path, digest = args.solidity_teacher
        if args.task != "classifier" or args.phase != "full" or args.offline or args.recipe != "none":
            raise ValueError("solidity teacher targets require a full, unaugmented classifier experiment")
        target_path = Path(target_path)
        if sha256_file(target_path) != digest:
            raise ValueError("solidity teacher file does not match its SHA-256")
        cfg.update(solidity_teacher_sha256=digest, solidity_teacher_loss_weight=0.5)
        training_options["solidity_teacher"] = target_path
    if args.reader_votes is not None:
        target_path, digest = args.reader_votes
        if args.task != "segmenter" or args.phase != "full" or args.offline:
            raise ValueError("reader votes require a full segmenter experiment using original training crops")
        target_path = Path(target_path)
        if sha256_file(target_path) != digest:
            raise ValueError("reader-vote archive does not match its SHA-256")
        cfg.update(reader_votes_sha256=digest, reader_vote_loss_weight=0.10)
        training_options["reader_votes"] = target_path
    if args.split_directory is not None or args.cover_all_training:
        if args.task != "segmenter" or args.phase != "full" or args.offline:
            raise ValueError("the study split and full coverage require a full original-crop segmenter experiment")
        if args.split_directory is not None:
            cfg["experimental_split_sha256"] = {
                name: sha256_file(args.split_directory / f"{name}.csv") for name in ("train", "val")
            }
            training_options["split_directory"] = args.split_directory
        if args.cover_all_training:
            cfg["cover_all_train"] = True
    directory = get_settings().runs_dir / args.run_name
    directory.mkdir(parents=True, exist_ok=True)
    config_path = directory / "experiment.json"
    if config_path.is_file() and json.loads(config_path.read_text(encoding="utf-8")) != cfg:
        raise ValueError(f"experiment {args.run_name} already has a different configuration")
    config_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    remote = f"gdrive:lungscope/runs/{args.task}/{args.run_name}"
    _rclone_copyto(config_path, f"{remote}/experiment.json")
    source = record_execution_source(directory, config_path, remote, args.split_directory)
    train = segmenter.train if args.task == "segmenter" else classifier.train
    started = time.perf_counter()
    result = train(cfg, **training_options)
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
        report = evaluate_best(args.task, cfg, checkpoint, split_directory=args.split_directory)
        report["elapsed_seconds"] = time.perf_counter() - started
        report["last_epoch"] = result["epoch"]
        report["last_step"] = result["steps"]
        if args.task == "segmenter":
            validation_files = ("validation-cases.json", "validation-shift5-cases.json")
        else:
            validation_files = (f"validation-epoch-{report['selected_epoch']:03d}.json",)
        report["validation_files_sha256"] = {name: sha256_file(directory / name) for name in validation_files}
        for name in validation_files:
            _rclone_copyto(directory / name, f"{remote}/{name}")
    report["execution_source"] = source
    receipt = directory / "evaluation.json"
    receipt.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _rclone_copyto(receipt, f"{remote}/evaluation.json")
    print("NODULE_EXPERIMENT " + json.dumps(report), flush=True)
    return 1 if report.get("passed") is False else 0


if __name__ == "__main__":
    raise SystemExit(main())
