"""Segmenter training.

``python -m lungscope.train.segmenter --config configs/segmenter.yaml [--recipe mix] [--use-offline-aug] [--resume] [--tiny]``

``--tiny`` overfits one synthetic sphere on a small SegResNet so the workstation can
check that the loss moves. The full path reads the nodule cache, windows HU to 0..1,
and jitters the 96³ crop by up to 8 mm inside the 128³ cube.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from monai.losses import DiceCELoss

from lungscope.data.detector_shards import sha256_file
from lungscope.eval.seg_metrics import crop_with_jitter, evaluate_segmenter, window_unit
from lungscope.models.segmenter import build_segmenter
from lungscope.train.common import (
    EpochRun,
    apply_optimizer_step,
    backward_training_loss,
    initialize_model,
    load_yaml,
    seed_training,
    training_device,
)
from lungscope.train.nodule_data import OnlineNoduleTransform, load_nodule_record, nodule_records
from lungscope.train.reader_votes import load_vote_archive, materialize_votes


def _sample_crop_mix(order, original, *, original_count, crop_count):
    """Take quota-matched crops in their original shuffled order."""
    ordered_original = original[order]
    ordered_offline = ~ordered_original
    take_original = ordered_original & (np.cumsum(ordered_original) <= original_count)
    take_offline = ordered_offline & (np.cumsum(ordered_offline) <= crop_count - original_count)
    return order[take_original | take_offline]


def _tiny_steps(steps: int) -> list[float]:
    torch.manual_seed(0)
    model = build_segmenter({"init_filters": 8, "blocks_down": (1, 1), "blocks_up": (1,)})
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = DiceCELoss(sigmoid=True)
    grid = np.ogrid[:32, :32, :32]
    mask = (grid[0] - 16) ** 2 + (grid[1] - 16) ** 2 + (grid[2] - 16) ** 2 <= 36
    image = np.where(mask, 40.0, -850.0).astype(np.float32)
    inputs = torch.tensor(window_unit(image, -1000.0, 400.0))[None, None]
    target = torch.tensor(mask.astype(np.float32))[None, None]
    losses = []
    model.train()
    for _ in range(steps):
        logits = model(inputs)
        loss = loss_fn(logits, target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    return losses


def train(
    cfg: dict, *, resume: bool = False, tiny: bool = False, recipe: str | None = None,
    use_offline_aug: bool = False, stop_after_epoch: int | None = None,
    initial_checkpoint: Path | None = None, reader_votes: Path | None = None,
    split_directory: Path | None = None,
) -> dict:
    cfg = {**cfg, "recipe": recipe or cfg.get("recipe", "mix"),
           "use_offline_aug": use_offline_aug or bool(cfg.get("use_offline_aug", False))}
    if tiny:
        losses = _tiny_steps(int(cfg.get("tiny_steps", 4)))
        return {"losses": losses, "recipe": cfg["recipe"], "use_offline_aug": cfg["use_offline_aug"]}
    device = training_device(cfg)
    seed = int(cfg.get("seed", 17))
    seed_training(seed)
    model = build_segmenter(cfg.get("arch_args")).to(device)
    foreground_prior = cfg.get("foreground_prior")
    if foreground_prior is not None:
        probability = float(foreground_prior)
        if not 0.0 < probability < 1.0:
            raise ValueError("foreground prior must be in (0, 1)")
        torch.nn.init.constant_(model.conv_final[-1].conv.bias, math.log(probability / (1.0 - probability)))
    initialize_model(model, cfg, initial_checkpoint, resume=resume)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.get("lr", 2e-4)),
        weight_decay=float(cfg.get("weight_decay", 1e-4)),
    )
    epochs = int(cfg["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    amp = bool(cfg.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    overfit = bool(cfg.get("overfit", False))
    if split_directory is not None:
        if overfit:
            raise ValueError("the expanded split applies to full segmenter training")
        split_hashes = {name: sha256_file(split_directory / f"{name}.csv") for name in ("train", "val")}
        if cfg.get("experimental_split_sha256", split_hashes) != split_hashes:
            raise ValueError("experimental split differs from the training configuration")
        cfg["experimental_split_sha256"] = split_hashes
    records = nodule_records("train", offline=cfg["use_offline_aug"], split_directory=split_directory)
    vote_weight = float(cfg.get("reader_vote_loss_weight", 0.0))
    if reader_votes is not None and (cfg["use_offline_aug"] or overfit or not 0 < vote_weight <= 1):
        raise ValueError("reader votes require original training crops and a loss weight in (0, 1]")
    if (reader_votes is None) != (vote_weight == 0):
        raise ValueError("reader votes and their loss weight must be supplied together")
    vote_records = {}
    if reader_votes is not None:
        vote_digest = sha256_file(reader_votes)
        if cfg.get("reader_votes_sha256", vote_digest) != vote_digest:
            raise ValueError("reader-vote archive differs from the training configuration")
        cfg["reader_votes_sha256"] = vote_digest
        vote_records = load_vote_archive(reader_votes)
    if overfit:
        if cfg["use_offline_aug"] or cfg["recipe"] != "none" or len(records) < 8:
            raise ValueError("segmenter overfit needs eight or more original, unaugmented training cases")
        records = [records[index] for index in np.random.default_rng(seed).choice(len(records), 8, replace=False)]
    validation = records if overfit else nodule_records("val", split_directory=split_directory)
    transform = OnlineNoduleTransform(
        "segmenter", cfg["recipe"], seed, translation_max_vox=cfg.get("online_translation_max_vox"),
    )
    run = EpochRun(
        "segmenter", cfg, model, opt, [records, validation, transform.configuration],
        resume=resume, scheduler=scheduler, scaler=scaler,
    )
    positive_weight = cfg.get("positive_weight")
    loss_fn = DiceCELoss(
        sigmoid=True, lambda_ce=float(cfg.get("lambda_ce", 1.0)),
        squared_pred=bool(cfg.get("dice_squared", False)),
        weight=torch.tensor([float(positive_weight)], device=device) if positive_weight is not None else None,
    )
    window = tuple(cfg.get("window", [-1000.0, 400.0]))
    jitter = 0.0 if overfit else float(cfg.get("jitter_mm", 8.0))
    radial_jitter = bool(cfg.get("radial_jitter", False))
    near_jitter = cfg.get("near_jitter")
    if near_jitter is not None:
        near_radius = float(near_jitter["radius_mm"])
        near_fraction = float(near_jitter["fraction"])
        if not radial_jitter or not 0 < near_radius < jitter or not 0 < near_fraction < 1:
            raise ValueError("near-centre jitter requires a smaller radial limit and a fraction in (0, 1)")
    out = int(cfg.get("input_size", 96))
    focus_size = int(cfg.get("focused_loss_size", 0))
    focused_slice = None
    if focus_size:
        if not 0 < focus_size < out or (out - focus_size) % 2:
            raise ValueError("focused loss must use a symmetrically centred subvolume")
        offset = (out - focus_size) // 2
        focused_slice = (slice(None), slice(None), *(slice(offset, offset + focus_size),) * 3)
        focused_loss = DiceCELoss(sigmoid=True)
    updates = int(cfg.get("updates_per_epoch", len(records)))
    accumulation = cfg.get("gradient_accumulation", 1)
    if type(accumulation) is not int or accumulation < 1:
        raise ValueError("segmenter gradient accumulation must be a positive integer")
    step_attempts = (updates + accumulation - 1) // accumulation
    interval = int(cfg.get("validate_every", 1))
    patience = int(cfg.get("patience", epochs))
    end = min(epochs, stop_after_epoch) if stop_after_epoch is not None else epochs
    cover_train = bool(cfg.get("cover_all_train", False))
    if cover_train and (updates < len(records) or cfg["use_offline_aug"] or overfit):
        raise ValueError("full coverage needs enough updates for every original training crop")
    if updates < 1 or (not cover_train and updates > len(records)) or min(interval, patience, epochs) < 1:
        raise ValueError("invalid segmenter epoch, evaluation or update budget")
    original_fraction = cfg.get("original_crop_fraction")
    if original_fraction is not None:
        if not cfg["use_offline_aug"] or not 0 < original_fraction < 1:
            raise ValueError("an original crop fraction needs mixed original and offline records")
        original = np.array([not row["offline"] for row in records])
        original_count = round(updates * original_fraction)
        offline_count = updates - original_count
        if not (0 < original_count <= original.sum() and 0 < offline_count <= (~original).sum()):
            raise ValueError("the original and offline crop quotas exceed the available epoch budget")
    for epoch in range(run.epoch + 1, end + 1):
        if overfit and run.best is not None and run.best[0] >= 0.90:
            break
        if run.best_epoch and run.epoch - run.best_epoch >= patience * interval:
            break
        model.train()
        rng = np.random.default_rng([seed, epoch])
        near_draws = None
        if near_jitter is not None:
            near_draws = np.random.default_rng([seed, epoch, 1]).random(updates) < near_fraction
        losses = []
        skipped = 0
        order = rng.permutation(len(records))
        indices = order[:updates]
        if cover_train and updates > len(records):
            extra_count = updates - len(records)
            extras = np.random.default_rng([seed, epoch, 2]).choice(
                len(records), size=extra_count, replace=extra_count > len(records),
            )
            indices = np.concatenate((indices, extras))
        if original_fraction is not None:
            indices = _sample_crop_mix(order, original, original_count=original_count, crop_count=updates)
        vote_updates = 0
        if vote_records and any(records[index]["uid"] not in vote_records for index in indices):
            raise ValueError("the reader-vote archive does not cover the scheduled training crops")
        for draw, index in enumerate(indices):
            case = load_nodule_record(records[index])
            if not np.allclose(case["spacing_xyz"], 1.0):
                raise ValueError("segmenter training expects 1 mm nodule crops")
            radius = near_radius if near_draws is not None and near_draws[draw] else jitter
            vote_count = 1
            supervision = case["mask"]
            if vote_records:
                supervision, vote_count = materialize_votes(vote_records[case["uid"]], supervision)
            image, supervision = crop_with_jitter(
                case["image"], supervision, out, radius, float(case["spacing_xyz"][0]), rng,
                radial=radial_jitter,
            )
            if vote_count > 1:
                image, supervision = transform(image, supervision, epoch, draw, keep_mask_values=True)
                packed = supervision.astype(np.uint8)
                mask = (packed & 1) != 0
                supervision = packed >> 1
            else:
                image, mask = transform(image, supervision, epoch, draw)
            inputs = torch.as_tensor(window_unit(image, *window), device=device)[None, None]
            target = torch.as_tensor(mask.astype(np.float32), device=device)[None, None]
            vote_target = None
            if vote_count > 1 and np.any((supervision > 0) & (supervision < vote_count)):
                vote_target = torch.as_tensor(supervision / np.float32(vote_count), device=device)[None, None]
                vote_updates += 1
            with torch.autocast(device.type, enabled=amp):
                logits = model(inputs)
                loss = loss_fn(logits.float(), target)
                if focused_slice is not None:
                    loss = loss + focused_loss(logits[focused_slice].float(), target[focused_slice])
                if vote_target is not None:
                    disputed = (vote_target > 0) & (vote_target < 1)
                    soft_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                        logits.float(), vote_target, reduction="none",
                    )
                    loss = loss + vote_weight * (soft_loss * disputed).sum() / disputed.sum()
            group_offset = draw % accumulation
            group_size = min(accumulation, updates - draw + group_offset)
            value = backward_training_loss(loss, opt, scaler, reset=group_offset == 0, divisor=group_size)
            losses.append(value)
            if group_offset + 1 < group_size:
                continue
            applied = apply_optimizer_step(opt, scaler, inspect=run.step == 0)
            if run.step == 0 and applied:
                print(f"TRAIN_UPDATE segmenter {inputs.device} {tuple(inputs.shape)} "
                      f"input={inputs.dtype} logits={logits.dtype} amp={amp}", flush=True)
            run.step += int(applied)
            skipped += int(not applied)
        if skipped == step_attempts:
            raise RuntimeError("segmenter applied no optimizer updates")
        metrics = {"loss": float(np.mean(losses)), "epoch_updates": step_attempts - skipped,
                   "amp_skipped": skipped, "recipe": cfg["recipe"], "offline": cfg["use_offline_aug"]}
        if accumulation > 1:
            metrics.update(epoch_crops=updates, gradient_accumulation=accumulation)
        if original_fraction is not None:
            metrics.update(original_crop_attempts=original_count, offline_crop_attempts=offline_count)
        if near_draws is not None:
            metrics["near_jitter_attempts"] = int(near_draws.sum())
        if vote_records:
            metrics["reader_vote_attempts"] = vote_updates
        if cover_train:
            metrics.update(distinct_training_crops=len(records), repeated_training_crops=updates - len(records))
        score = None
        if epoch % interval == 0 or epoch == epochs:
            val = evaluate_segmenter(
                model, "train" if overfit else "val", cases=(load_nodule_record(row) for row in validation),
                input_size=out, window=window, dice_only=True,
            )
            metrics["validation"] = val
            score = (val["dice"],)
        run.finish_epoch(epoch, metrics, score)
    return {**run.metrics, "steps": run.step, "use_offline_aug": cfg["use_offline_aug"]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/segmenter.yaml"))
    parser.add_argument("--recipe", default=None)
    parser.add_argument("--use-offline-aug", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after-epoch", type=int)
    parser.add_argument("--tiny", action="store_true")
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
