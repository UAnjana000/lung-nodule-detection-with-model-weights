"""Classifier training and the masked solidity/calcification loss.

``python -m lungscope.train.classifier --config configs/classifier.yaml [--resume] [--tiny] [--recipe mix] [--use-offline-aug]``
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from lungscope.models.classifier import build_classifier
from lungscope.train.common import (
    EpochRun,
    initialize_model,
    load_yaml,
    seed_training,
    training_device,
    update_parameters,
)
from lungscope.train.nodule_data import (
    OnlineNoduleTransform, classifier_input, load_nodule_record, nodule_records,
)

_SOL = {"ggo": 0, "part_solid": 1, "solid": 2}
_MISSING = {None, -1, "-1", "missing", "None", "none", "nan", "NaN", "null", "", "<NA>"}


def _items(value, n: int) -> list:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value] * n


def _missing(value) -> bool:
    if value in _MISSING:
        return True
    if isinstance(value, float) and value != value:
        return True
    return False


def encode_batch(values, kind: str, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Integer targets and a keep-mask. Missing labels stay at -1 and ``keep`` is false."""
    items = _items(values, n)
    if len(items) != n:
        raise ValueError(f"expected {n} {kind} labels, got {len(items)}")
    index = torch.full((n,), -1, dtype=torch.long)
    keep = torch.zeros(n, dtype=torch.bool)
    for i, value in enumerate(items):
        if _missing(value):
            continue
        if kind == "solidity":
            if isinstance(value, str):
                mapped = _SOL.get(value)
            else:
                mapped = int(value)
                if mapped not in (0, 1, 2):
                    mapped = None
        else:
            if isinstance(value, str):
                if value.lower() in {"true", "1", "1.0"}:
                    mapped = 1
                elif value.lower() in {"false", "0", "0.0"}:
                    mapped = 0
                else:
                    mapped = None
            elif isinstance(value, bool) or value in (0, 1):
                mapped = int(bool(value) if isinstance(value, bool) else value)
            else:
                mapped = None
        if mapped is None:
            continue
        index[i] = mapped
        keep[i] = True
    return index, keep


def masked_loss(logits, solidity, calc, weights, lam) -> torch.Tensor:
    """Weighted CE on solidity plus ``lam`` times weighted BCE on calcification.

    A label of ``-1``, ``"missing"`` or ``"None"`` is left out of its loss. When every
    label in the batch is missing, the result is ``0 * logits.sum()``: zero, not NaN,
    and still attached to the graph.
    """
    n = int(logits.shape[0])
    sol_idx, sol_keep = encode_batch(solidity, "solidity", n)
    calc_idx, calc_keep = encode_batch(calc, "calcification", n)
    sol_idx = sol_idx.to(logits.device)
    calc_idx = calc_idx.to(logits.device)
    sol_keep = sol_keep.to(logits.device)
    calc_keep = calc_keep.to(logits.device)
    if not bool(sol_keep.any()) and not bool(calc_keep.any()):
        return logits.sum() * 0.0

    sol_weight = None
    calc_weight = None
    if isinstance(weights, dict):
        sol_weight = weights.get("solidity")
        calc_weight = weights.get("calcification")
        if sol_weight is not None:
            sol_weight = torch.as_tensor(sol_weight, dtype=logits.dtype, device=logits.device)
        if calc_weight is not None:
            calc_weight = torch.as_tensor(calc_weight, dtype=logits.dtype, device=logits.device)
    loss = logits.sum() * 0.0
    if bool(sol_keep.any()):
        loss = loss + F.cross_entropy(
            logits[sol_keep, :3], sol_idx[sol_keep], weight=sol_weight, reduction="none",
        ).mean()
    if bool(calc_keep.any()):
        target = calc_idx[calc_keep].to(dtype=logits.dtype)
        loss = loss + float(lam) * F.binary_cross_entropy_with_logits(
            logits[calc_keep, 3], target, pos_weight=calc_weight
        )
    return loss


def _tiny_steps(cfg: dict, steps: int) -> list[float]:
    torch.manual_seed(0)
    model = build_classifier(cfg.get("arch_args"))
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("lr", 2e-4)), weight_decay=1e-4)
    losses = []
    model.train()
    for _ in range(steps):
        image = torch.randn(4, 2, 64, 64, 64)
        logits = model(image)
        target = logits.detach().argmax(dim=-1).clamp(max=2)
        loss = masked_loss(logits, target, torch.ones(4), None, float(cfg.get("lambda", 1.0)))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    return losses


def train(
    cfg: dict, *, resume: bool = False, tiny: bool = False, recipe: str | None = None,
    use_offline_aug: bool = False, stop_after_epoch: int | None = None,
    initial_checkpoint: Path | None = None, solidity_teacher: Path | None = None,
) -> dict:
    """Train, or run the synthetic tiny loop when ``tiny`` is set."""
    cfg = {**cfg, "recipe": recipe or cfg.get("recipe", "mix"),
           "use_offline_aug": use_offline_aug or bool(cfg.get("use_offline_aug", False))}
    if tiny:
        losses = _tiny_steps(cfg, int(cfg.get("tiny_steps", 2)))
        return {"losses": losses, "recipe": cfg["recipe"], "use_offline_aug": cfg["use_offline_aug"]}
    from lungscope.eval.cls_metrics import evaluate_classifier

    device = training_device(cfg)
    seed = int(cfg.get("seed", 17))
    seed_training(seed)
    model = build_classifier(cfg.get("arch_args")).to(device)
    initialize_model(model, cfg, initial_checkpoint, resume=resume)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("lr", 2e-4)), weight_decay=float(cfg.get("weight_decay", 1e-4)))
    amp = bool(cfg.get("amp", False)) and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    records = nodule_records("train", offline=cfg["use_offline_aug"])
    overfit = bool(cfg.get("overfit", False))
    if overfit:
        if cfg["use_offline_aug"] or cfg["recipe"] != "none":
            raise ValueError("classifier overfit needs original, unaugmented training cases")
        records = overfit_cohort(records, seed)
    validation = records if overfit else nodule_records("val")
    records, sampling, weights, counts = fit_training_labels(
        records, balance_exponent=float(cfg.get("balance_exponent", 1.0)),
    )
    teacher_targets = {}
    teacher_weight = 0.0
    if solidity_teacher is not None or "solidity_teacher_sha256" in cfg:
        if overfit or cfg["recipe"] != "none" or cfg["use_offline_aug"]:
            raise ValueError("centered solidity teacher targets require original, unaugmented training crops")
        teacher_targets = load_solidity_teacher(solidity_teacher, cfg.get("solidity_teacher_sha256"), records)
        teacher_weight = float(cfg["solidity_teacher_loss_weight"])
        if not np.isfinite(teacher_weight) or teacher_weight <= 0:
            raise ValueError("solidity teacher loss weight must be finite and positive")
        print(f"SOLIDITY_TEACHER_TARGETS {len(teacher_targets)} weight={teacher_weight}", flush=True)
    transform = OnlineNoduleTransform("classifier", cfg["recipe"], seed)
    run = EpochRun(
        "classifier", cfg, model, opt, [records, validation, transform.configuration],
        resume=resume, scaler=scaler,
    )
    epochs = int(cfg["epochs"])
    updates = int(cfg.get("updates_per_epoch", len(records)))
    interval = int(cfg.get("validate_every", 1))
    patience = int(cfg.get("patience", epochs))
    end = min(epochs, stop_after_epoch) if stop_after_epoch is not None else epochs
    size = int(cfg.get("input_size", 64))
    windows = cfg.get("windows", [[-1000.0, 400.0], [-200.0, 1500.0]])
    if min(updates, interval, patience, epochs) < 1:
        raise ValueError("invalid classifier epoch, evaluation or update budget")
    print(f"CLASSIFIER_LABEL_COUNTS {counts} weights={weights}", flush=True)

    def validation_batches():
        for row in validation:
            case = load_nodule_record(row)
            yield {**row, "image": classifier_input(case["image"], windows, size)}

    for epoch in range(run.epoch + 1, end + 1):
        if overfit and run.best is not None and run.best[0] == 1.0:
            break
        if run.best_epoch and run.epoch - run.best_epoch >= patience * interval:
            break
        model.train()
        rng = np.random.default_rng([seed, epoch])
        indices = rng.permutation(len(records)) if overfit else rng.choice(len(records), updates, replace=True, p=sampling)
        losses = []
        skipped = 0
        teacher_updates = 0
        for draw, index in enumerate(indices):
            row = records[index]
            case = load_nodule_record(row)
            source, _ = transform(case["image"], case["mask"], epoch, draw)
            image = torch.as_tensor(classifier_input(source, windows, size), device=device)[None]
            with torch.autocast(device.type, enabled=amp):
                logits = model(image)
                loss = masked_loss(
                    logits.float(), [row["solidity"]], [row["calcification"]], weights,
                    float(cfg.get("lambda", 1.0)),
                )
                if (teacher_target := teacher_targets.get(row["uid"])) is not None:
                    probabilities = torch.as_tensor(teacher_target, dtype=torch.float32, device=device)
                    soft_loss = -(probabilities * F.log_softmax(logits[0, :3].float(), dim=0)).sum()
                    loss = loss + teacher_weight * soft_loss
            value, applied = update_parameters(loss, opt, scaler, inspect=run.step == 0)
            if run.step == 0 and applied:
                print(f"TRAIN_UPDATE classifier {image.device} {tuple(image.shape)} "
                      f"input={image.dtype} logits={logits.dtype} amp={amp}", flush=True)
            run.step += int(applied)
            skipped += int(not applied)
            teacher_updates += int(applied and teacher_target is not None)
            losses.append(value)
        if skipped == len(indices):
            raise RuntimeError("classifier applied no optimizer updates")
        metrics = {"loss": float(np.mean(losses)), "recipe": cfg["recipe"], "offline": cfg["use_offline_aug"],
                   "epoch_updates": len(indices) - skipped, "amp_skipped": skipped, "class_counts": counts}
        if teacher_targets:
            metrics["solidity_teacher_updates"] = teacher_updates
        score = None
        if epoch % interval == 0 or epoch == epochs:
            started = time.perf_counter()
            predictions = run.directory / f"validation-epoch-{epoch:03d}.json"
            val = evaluate_classifier(
                model, "train" if overfit else "val", batches=validation_batches(),
                threshold=0.5 if overfit else None,
                predictions_path=predictions if not overfit else None,
            )
            if val["calc_auroc"] is None:
                raise RuntimeError("classifier validation requires both calcification classes")
            metrics["validation"] = val
            elapsed = time.perf_counter() - started
            (run.directory / f"validation-epoch-{epoch:03d}.timing.json").write_text(
                json.dumps({"seconds": elapsed}) + "\n", encoding="utf-8",
            )
            if not overfit:
                metrics["validation_predictions"] = predictions.name
            if overfit:
                sol_accuracy = sum(val["confusion_matrix"][i][i] for i in range(3)) / 16
                score = (min(sol_accuracy, val["calc_accuracy"]), sol_accuracy + val["calc_accuracy"])
            else:
                qualified = val["macro_f1"] >= 0.50 and val["calc_auroc"] >= 0.85
                score = (float(qualified), val["macro_f1"], val["calc_auroc"])
        run.finish_epoch(epoch, metrics, score)
    return {**run.metrics, "steps": run.step}


def load_solidity_teacher(path: Path | None, expected_sha256: str | None, records: list[dict]) -> dict:
    """Load probability targets for exactly the known solidity labels of frozen train."""
    from lungscope.data.detector_shards import sha256_file
    from lungscope.settings import get_settings

    if path is None or sha256_file(path) != expected_sha256:
        raise ValueError("solidity teacher file does not match the configured digest")
    payload = json.loads(path.read_text(encoding="utf-8"))
    expected_split = sha256_file(get_settings().splits_dir / "train.csv")
    targets = payload.get("probabilities", {})
    expected = {row["uid"] for row in records if row["solidity"] in _SOL}
    if (payload.get("version") != 1 or payload.get("split") != "train"
            or payload.get("classes") != list(_SOL) or payload.get("train_split_sha256") != expected_split
            or not expected or not isinstance(targets, dict) or set(targets) != expected):
        raise ValueError("solidity teacher targets do not match the known frozen training cases")
    values = np.asarray(list(targets.values()), dtype=np.float64)
    if (values.shape != (len(expected), 3) or not np.isfinite(values).all()
            or (values < 0).any() or not np.allclose(values.sum(axis=1), 1.0)):
        raise ValueError("solidity teacher must provide three valid class probabilities per case")
    return targets


def fit_training_labels(records, *, balance_exponent=1.0):
    """Fit class weights on original train labels and sample both labelled heads."""
    if not 0 < balance_exponent <= 1:
        raise ValueError("classifier balance exponent must be in (0, 1]")
    kinds = ("solidity", "calcification")
    targets = [encode_batch([row[kind] for row in records], kind, len(records))[0].numpy() for kind in kinds]
    original = np.array([not row["offline"] for row in records])
    counts = [
        np.bincount(target[original & (target >= 0)], minlength=classes)
        for target, classes in zip(targets, (3, 2))
    ]
    if any((count == 0).any() for count in counts):
        raise RuntimeError("classifier train split is missing a task class")
    weights = {
        "solidity": ((counts[0].sum() / (len(counts[0]) * counts[0])) ** balance_exponent).tolist(),
        "calcification": float((counts[1][0] / counts[1][1]) ** balance_exponent),
    }
    sampling = np.zeros(len(records))
    for target, classes in zip(targets, (3, 2)):
        valid = target >= 0
        frequency = np.bincount(target[valid], minlength=classes)
        mass = np.power(frequency[target[valid]].astype(float), -balance_exponent)
        sampling[valid] += mass / mass.sum()
    keep = sampling > 0
    retained = [row for row, good in zip(records, keep) if good]
    print(f"CLASSIFIER_LABEL_COVERAGE retained={len(retained)} of {len(records)}", flush=True)
    return retained, sampling[keep] / sampling.sum(), weights, dict(zip(kinds, [c.tolist() for c in counts]))


def overfit_cohort(records, seed):
    count = len(records)
    sol, _ = encode_batch([row["solidity"] for row in records], "solidity", count)
    calc, _ = encode_batch([row["calcification"] for row in records], "calcification", count)
    order = np.random.default_rng(seed).permutation(count)
    eligible = [int(index) for index in order if sol[index] >= 0 and calc[index] >= 0]
    if len(eligible) < 16:
        raise RuntimeError("classifier overfit requires 16 fully labelled training nodules")
    selected = {}
    for labels, classes in ((sol, 3), (calc, 2)):
        for label in range(classes):
            index = next((index for index in eligible if labels[index] == label), None)
            if index is None:
                raise RuntimeError("classifier overfit train cohort is missing a required class")
            selected[index] = records[index]
    for index in eligible:
        if len(selected) == 16:
            break
        selected[index] = records[index]
    return list(selected.values())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/classifier.yaml"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after-epoch", type=int)
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--recipe", default=None)
    parser.add_argument("--use-offline-aug", action="store_true")
    args = parser.parse_args(argv)
    result = train(
        load_yaml(args.config),
        resume=args.resume,
        tiny=args.tiny,
        recipe=args.recipe,
        use_offline_aug=args.use_offline_aug,
        stop_after_epoch=args.stop_after_epoch,
    )
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
