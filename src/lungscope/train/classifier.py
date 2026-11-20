"""Classifier training and the masked solidity/calcification loss.

``python -m lungscope.train.classifier --config configs/classifier.yaml [--resume] [--tiny] [--recipe mix] [--use-offline-aug]``
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from lungscope.models.classifier import build_classifier
from lungscope.train.common import (
    load_checkpoint,
    load_yaml,
    restore_run,
    run_dir,
    save_checkpoint,
    sync_epoch,
    write_metrics,
)

_SOL = {"ggo": 0, "part_solid": 1, "solid": 2}
_MISSING = {None, -1, "-1", "missing", "None", "none", "nan", "NaN", "null", ""}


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
                if value.lower() in {"true", "1"}:
                    mapped = 1
                elif value.lower() in {"false", "0"}:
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
        loss = loss + F.cross_entropy(logits[sol_keep, :3], sol_idx[sol_keep], weight=sol_weight)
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


def train(cfg: dict, *, resume: bool = False, tiny: bool = False, recipe: str | None = None, use_offline_aug: bool = False) -> dict:
    """Train, or run the synthetic tiny loop when ``tiny`` is set."""
    if tiny:
        losses = _tiny_steps(cfg, int(cfg.get("tiny_steps", 2)))
        return {"losses": losses, "recipe": recipe or cfg.get("recipe", "mix"), "use_offline_aug": use_offline_aug}
    model = build_classifier(cfg.get("arch_args"))
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("lr", 2e-4)), weight_decay=float(cfg.get("weight_decay", 1e-4)))
    run_name = str(cfg.get("run_name", "classifier"))
    directory = run_dir(run_name)
    start = 0
    if resume:
        restore_run("classifier", run_name, directory)
        if (directory / "last.pt").is_file():
            start = int(load_checkpoint(directory / "last.pt", model, opt).get("step", 0))
    # The full loader reads the nodule cache. It is what the L4 job calls.
    from lungscope.eval.cls_metrics import _iter_classifier_batches

    rows = list(_iter_classifier_batches("train"))
    if not rows:
        raise RuntimeError("classifier training found no cached nodules")
    model.train()
    step = start
    last = 0.0
    for epoch in range(int(cfg.get("epochs", 1))):
        for row in rows:
            image = torch.as_tensor(row["image"], dtype=torch.float32).unsqueeze(0)
            logits = model(image)
            loss = masked_loss(logits, [row["solidity"]], [row["calcification"]], cfg.get("class_weights"), float(cfg.get("lambda", 1.0)))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            last = float(loss.detach())
        metrics = {"loss": last, "epoch": epoch, "step": step}
        save_checkpoint(directory / "last.pt", model, opt, step, metrics)
        save_checkpoint(directory / "best.pt", model, None, step, metrics)
        write_metrics(directory, metrics)
        sync_epoch("classifier", run_name, directory)
    return {"steps": step, "loss": last, "recipe": recipe or cfg.get("recipe", "mix")}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/classifier.yaml"))
    parser.add_argument("--resume", action="store_true")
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
    )
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
