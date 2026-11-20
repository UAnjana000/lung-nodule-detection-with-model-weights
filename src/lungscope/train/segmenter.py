"""Segmenter training.

``python -m lungscope.train.segmenter --config configs/segmenter.yaml [--recipe mix] [--use-offline-aug] [--resume] [--tiny]``

``--tiny`` overfits one synthetic sphere on a small SegResNet so the workstation can
check that the loss moves. The full path reads the nodule cache, windows HU to 0..1,
and jitters the 96³ crop by up to 8 mm inside the 128³ cube.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from monai.losses import DiceCELoss

from lungscope.eval.seg_metrics import crop_with_jitter, iter_segmenter_cases, window_unit
from lungscope.models.segmenter import build_segmenter
from lungscope.train.common import (
    load_checkpoint,
    load_yaml,
    restore_run,
    run_dir,
    save_checkpoint,
    sync_epoch,
    write_metrics,
)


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


def train(cfg: dict, *, resume: bool = False, tiny: bool = False, recipe: str | None = None, use_offline_aug: bool = False) -> dict:
    if tiny:
        losses = _tiny_steps(int(cfg.get("tiny_steps", 4)))
        return {"losses": losses, "recipe": recipe or cfg.get("recipe", "mix"), "use_offline_aug": use_offline_aug}
    model = build_segmenter(cfg.get("arch_args"))
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.get("lr", 2e-4)),
        weight_decay=float(cfg.get("weight_decay", 1e-4)),
    )
    run_name = str(cfg.get("run_name", "segmenter"))
    directory = run_dir(run_name)
    if resume:
        restore_run("segmenter", run_name, directory)
        if (directory / "last.pt").is_file():
            load_checkpoint(directory / "last.pt", model, opt)
    loss_fn = DiceCELoss(sigmoid=True)
    rng = np.random.default_rng(int(cfg.get("seed", 17)))
    cases = list(iter_segmenter_cases("train"))
    if not cases:
        raise RuntimeError("segmenter training found no cached nodules")
    window = tuple(cfg.get("window", [-1000.0, 400.0]))
    jitter = float(cfg.get("jitter_mm", 8.0))
    out = int(cfg.get("input_size", 96))
    model.train()
    last = 0.0
    step = 0
    for epoch in range(int(cfg.get("epochs", 1))):
        for case in cases:
            image, mask = crop_with_jitter(
                case["image"], case["mask"], out, jitter, float(case["spacing_xyz"][0]), rng
            )
            inputs = torch.tensor(window_unit(image, window[0], window[1]))[None, None]
            target = torch.tensor(np.asarray(mask).astype(np.float32))[None, None]
            loss = loss_fn(model(inputs), target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            last = float(loss.detach())
        metrics = {"loss": last, "epoch": epoch, "step": step, "recipe": recipe or cfg.get("recipe")}
        save_checkpoint(directory / "last.pt", model, opt, step, metrics)
        save_checkpoint(directory / "best.pt", model, None, step, metrics)
        write_metrics(directory, metrics)
        sync_epoch("segmenter", run_name, directory)
    return {"steps": step, "loss": last, "use_offline_aug": use_offline_aug}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/segmenter.yaml"))
    parser.add_argument("--recipe", default=None)
    parser.add_argument("--use-offline-aug", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--tiny", action="store_true")
    args = parser.parse_args(argv)
    result = train(
        load_yaml(args.config),
        resume=args.resume,
        tiny=args.tiny,
        recipe=args.recipe,
        use_offline_aug=args.use_offline_aug,
    )
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
