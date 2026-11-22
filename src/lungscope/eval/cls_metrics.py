"""Solidity and calcification metrics. `ARCHITECTURE.md` section 3.3 and `STEPS.md` step 11."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, roc_curve

from lungscope.models.classifier import split_outputs
from lungscope.train.classifier import encode_batch

CLASS_NAMES = ("ggo", "part_solid", "solid")


def summarize(logits: torch.Tensor, solidity, calcification, *, threshold: float | None = 0.5) -> dict:
    """Metrics for one already-computed batch of logits. Missing labels are dropped."""
    sol_idx, sol_keep = encode_batch(solidity, "solidity", logits.shape[0])
    calc_idx, calc_keep = encode_batch(calcification, "calcification", logits.shape[0])
    probs, calc_prob = split_outputs(logits.detach())
    pred_sol = probs.argmax(dim=-1).cpu().numpy()
    sol_y = sol_idx.cpu().numpy()
    keep = sol_keep.cpu().numpy().astype(bool)
    result = {
        "macro_f1": 0.0,
        "per_class_precision": [0.0, 0.0, 0.0],
        "per_class_recall": [0.0, 0.0, 0.0],
        "confusion_matrix": [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
        "calc_auroc": None,
        "calc_sensitivity": None,
        "calc_specificity": None,
        "calc_accuracy": None,
        "calibration_error": None,
        "n_solidity": int(sol_keep.sum()),
        "n_calcification": int(calc_keep.sum()),
        "calc_threshold": threshold,
    }
    if keep.any():
        y = sol_y[keep]
        pred = pred_sol[keep]
        result["macro_f1"] = float(f1_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0))
        result["per_class_precision"] = [
            float(v) for v in precision_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
        ]
        result["per_class_recall"] = [
            float(v) for v in recall_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
        ]
        result["confusion_matrix"] = confusion_matrix(y, pred, labels=[0, 1, 2]).tolist()
    calc_keep_np = calc_keep.cpu().numpy().astype(bool)
    if calc_keep_np.any():
        y_calc = calc_idx.cpu().numpy()[calc_keep_np].astype(int)
        p_calc = calc_prob.detach().cpu().numpy()[calc_keep_np]
        if len(set(y_calc.tolist())) > 1:
            result["calc_auroc"] = float(roc_auc_score(y_calc, p_calc))
            if threshold is None:
                fpr, tpr, thresholds = roc_curve(y_calc, p_calc, drop_intermediate=False)
                valid = np.flatnonzero(np.isfinite(thresholds))
                threshold = float(thresholds[valid[np.argmax((tpr - fpr)[valid])]])
        threshold = 0.5 if threshold is None else threshold
        result["calc_threshold"] = threshold
        pred_c = (p_calc >= threshold).astype(int)
        result["calc_accuracy"] = float((pred_c == y_calc).mean())
        positives = y_calc == 1
        negatives = ~positives
        if positives.any():
            result["calc_sensitivity"] = float((pred_c[positives] == 1).mean())
        if negatives.any():
            result["calc_specificity"] = float((pred_c[negatives] == 0).mean())
        result["calibration_error"] = _ece(y_calc, p_calc)
    return result


def _ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    error = 0.0
    n = len(y)
    for lo, hi in zip(edges[:-1], edges[1:]):
        chosen = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if not chosen.any():
            continue
        error += (chosen.sum() / n) * abs(float(y[chosen].mean()) - float(p[chosen].mean()))
    return float(error)


def evaluate_classifier(
    model, split: str, *, batches=None, threshold: float | None = 0.5,
    predictions_path: Path | None = None,
) -> dict:
    """Run ``model`` on one split, or on ``batches`` of ``image``, ``solidity``, ``calcification``."""
    if split not in {"train", "val"}:
        raise ValueError("classifier evaluation does not read the test split")
    if threshold is None and split != "val":
        raise ValueError("fit the calcification threshold on validation only")
    rows = batches if batches is not None else _iter_classifier_batches(split)
    model.eval()
    device = next(model.parameters(), torch.empty(0)).device
    chunks = []
    sol_all = []
    calc_all = []
    case_rows = []
    with torch.no_grad():
        for batch in rows:
            image = torch.as_tensor(batch["image"], dtype=torch.float32, device=device)
            if image.ndim == 4:
                image = image.unsqueeze(0)
            logits = model(image)
            chunks.append(logits.cpu())
            sol_all.extend(_as_list(batch["solidity"]))
            calc_all.extend(_as_list(batch["calcification"]))
            if predictions_path is not None:
                if logits.shape[0] != 1 or "uid" not in batch or "patient" not in batch:
                    raise ValueError("saved predictions require one identified validation nodule per batch")
                case_rows.append({
                    "nodule_uid": batch["uid"], "patient_id": batch["patient"],
                    "solidity": str(batch["solidity"]), "calcification": str(batch["calcification"]),
                    "logits": chunks[-1][0].tolist(),
                })
    if not chunks:
        raise RuntimeError(f"no classifier cases for split {split!r}")
    metrics = summarize(torch.cat(chunks, dim=0), sol_all, calc_all, threshold=threshold)
    if predictions_path is not None:
        temporary = predictions_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(case_rows, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(predictions_path)
    return metrics


def _as_list(value) -> list:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _iter_classifier_batches(split: str):
    """One nodule per batch, two-channel 64³, from the nodule cache."""
    from lungscope.data.splits import load_split
    from lungscope.eval.seg_metrics import center_crop, window_unit
    from lungscope.preprocess.pipeline import load_nodule_cache, load_nodules

    patients = set(load_split(split)["patient_id"].astype(str))
    table = load_nodules()
    chosen = table[table["patient_id"].astype(str).isin(patients)]
    for row in chosen.itertuples():
        try:
            payload = load_nodule_cache(str(row.nodule_uid))
        except FileNotFoundError:
            continue
        image = np.asarray(payload["image"])
        wide = window_unit(center_crop(image, 64), -1000.0, 400.0)
        narrow = window_unit(center_crop(image, 64), -200.0, 1500.0)
        stacked = np.stack([wide, narrow], axis=0)
        yield {
            "uid": str(row.nodule_uid),
            "patient": str(row.patient_id),
            "image": stacked,
            "solidity": getattr(row, "solidity", None),
            "calcification": getattr(row, "calcification", None),
        }
