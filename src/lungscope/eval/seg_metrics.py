"""Dice, IoU, HD95, and the measurements those masks produce.

Diameter and volume go through :func:`lungscope.measure.geometry.measure_nodule` on the
crop's own ``Roi``, so a spacing bug cannot hide inside this module.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.ndimage import binary_erosion, distance_transform_edt

from lungscope.io.geometry import Roi
from lungscope.measure.geometry import measure_nodule


def window_unit(image: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Clip HU to ``[lo, hi]`` and scale to ``0..1``."""
    clipped = np.clip(np.asarray(image, dtype=np.float32), lo, hi)
    return (clipped - lo) / max(hi - lo, 1e-6)


def center_crop(array: np.ndarray, size: int) -> np.ndarray:
    """A centred cube. Arrays already at ``size`` are returned unchanged."""
    array = np.asarray(array)
    if array.shape[0] == size and array.shape[1] == size and array.shape[2] == size:
        return array
    start = [(int(axis) - size) // 2 for axis in array.shape]
    slices = tuple(slice(begin, begin + size) for begin in start)
    return array[slices]


def crop_with_jitter(image: np.ndarray, mask: np.ndarray, out: int, jitter_mm: float, spacing_mm: float,
                     rng, *, radial: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Crop ``out``³ from a larger cube with identical image and mask offsets.

    With ``radial=True`` the Euclidean displacement stays within ``jitter_mm``.
    The default retains the earlier per-axis distribution for existing training lineages.
    """
    image = np.asarray(image)
    mask = np.asarray(mask)
    if image.ndim != 3 or image.shape != mask.shape or not 0 < out <= min(image.shape):
        raise ValueError("jitter needs aligned 3D image and mask arrays that contain the crop")
    max_start = np.asarray(image.shape) - out
    bound = jitter_mm / spacing_mm
    limit = int(np.floor(bound) if radial else round(bound))
    start = max_start // 2
    if limit:
        delta = rng.integers(-limit, limit + 1, size=3)
        while radial and delta @ delta > bound * bound:
            delta = rng.integers(-limit, limit + 1, size=3)
        start = start + delta
    slices = tuple(slice(offset, offset + out) for offset in np.clip(start, 0, max_start))
    return image[slices], mask[slices]


def _surface(mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    if mask.sum() == 0:
        return mask
    eroded = binary_erosion(mask, iterations=1, border_value=0)
    surface = mask & ~eroded
    return surface if surface.any() else mask


def hd95_mm(pred: np.ndarray, gt: np.ndarray, spacing_xyz) -> float:
    """95th percentile symmetric surface distance, in millimetres."""
    pred = np.asarray(pred, dtype=bool)
    gt = np.asarray(gt, dtype=bool)
    spacing_zyx = np.asarray(spacing_xyz, dtype=np.float64)[::-1]
    if pred.sum() == 0 and gt.sum() == 0:
        return 0.0
    if pred.sum() == 0 or gt.sum() == 0:
        shape = np.asarray(pred.shape, dtype=np.float64)
        return float(np.linalg.norm((shape - 1.0) * spacing_zyx))
    pred_s = _surface(pred)
    gt_s = _surface(gt)
    # Distances are sampled only on the two surfaces. Their joint bounding box contains
    # every possible nearest point and keeps the distance transforms off empty padding.
    bounds = np.nonzero(pred_s | gt_s)
    region = tuple(slice(int(axis.min()), int(axis.max()) + 1) for axis in bounds)
    pred_s, gt_s = pred_s[region], gt_s[region]
    to_gt = distance_transform_edt(~gt_s, sampling=spacing_zyx)
    to_pred = distance_transform_edt(~pred_s, sampling=spacing_zyx)
    distances = np.concatenate([to_gt[pred_s], to_pred[gt_s]])
    return float(np.percentile(distances, 95))


def pair_metrics(pred: np.ndarray, gt: np.ndarray, spacing_xyz, origin_xyz=(0.0, 0.0, 0.0)) -> dict:
    """One crop: overlap, surface distance, and the measurement errors."""
    pred_b = np.asarray(pred).astype(bool)
    gt_b = np.asarray(gt).astype(bool)
    intersection = int((pred_b & gt_b).sum())
    pred_n = int(pred_b.sum())
    gt_n = int(gt_b.sum())
    union = int((pred_b | gt_b).sum())
    dice = 1.0 if pred_n + gt_n == 0 else (2.0 * intersection) / (pred_n + gt_n)
    iou = 1.0 if union == 0 else intersection / union
    roi = Roi(
        array=np.zeros(gt_b.shape, dtype=np.int16),
        spacing_xyz=tuple(float(v) for v in spacing_xyz),
        origin_xyz=tuple(float(v) for v in origin_xyz),
        direction=np.eye(3),
        center_zyx=tuple(float(v) for v in (np.asarray(gt_b.shape) - 1.0) / 2.0),
    )
    pred_m = measure_nodule(pred_b, roi)
    gt_m = measure_nodule(gt_b, roi)
    pred_d = 0.0 if pred_m is None else float(pred_m["diameter_mean_mm"])
    gt_d = 0.0 if gt_m is None else float(gt_m["diameter_mean_mm"])
    pred_v = 0.0 if pred_m is None else float(pred_m["volume_mm3"])
    gt_v = 0.0 if gt_m is None else float(gt_m["volume_mm3"])
    volume_rel = 0.0 if gt_v <= 0 else abs(pred_v - gt_v) / gt_v * 100.0
    return {
        "dice": float(dice),
        "iou": float(iou),
        "hd95_mm": hd95_mm(pred_b, gt_b, spacing_xyz),
        "diameter_abs_mm": abs(pred_d - gt_d),
        "volume_rel_pct": float(volume_rel),
    }


def _mean(rows: list[dict], key: str) -> float:
    return float(np.mean([row[key] for row in rows])) if rows else 0.0


def evaluate_segmenter(
    model, split: str, *, cases=None, input_size: int = 96, window=(-1000.0, 400.0),
    shift_mm: float = 0.0, dice_only: bool = False, scores_path: Path | None = None,
) -> dict:
    """Score ``model`` on one split.

    Each case is ``image`` (HU, ZYX), ``mask``, ``spacing_xyz`` and optional ``origin_xyz``.
    When ``cases`` is omitted the nodule cache for ``split`` is read.
    """
    if split not in {"train", "val"}:
        raise ValueError("segmenter evaluation supports train and validation")
    rows = cases if cases is not None else iter_segmenter_cases(split)
    model.eval()
    scored = []
    device = next(model.parameters(), torch.empty(0)).device
    with torch.no_grad():
        for case in rows:
            spacing = case.get("spacing_xyz", (1.0, 1.0, 1.0))
            start = [(axis - input_size) // 2 for axis in case["image"].shape]
            start[2] += round(shift_mm / float(spacing[0]))
            if any(offset < 0 or offset + input_size > axis for offset, axis in zip(start, case["image"].shape)):
                raise ValueError("shifted crop falls outside the nodule context")
            slices = tuple(slice(offset, offset + input_size) for offset in start)
            image, mask = case["image"][slices], case["mask"][slices]
            scaled = window_unit(image, *window)
            tensor = torch.as_tensor(scaled, dtype=torch.float32, device=device)[None, None]
            logits = model(tensor)
            pred = torch.sigmoid(logits)[0, 0].cpu().numpy() >= 0.5
            if dice_only:
                true = mask != 0
                size = int(pred.sum() + true.sum())
                row = {"dice": float(2.0 * (pred & true).sum() / size) if size else 1.0}
            else:
                row = pair_metrics(pred, mask, spacing, case.get("origin_xyz", (0.0, 0.0, 0.0)))
            if scores_path is not None:
                row.update(nodule_uid=str(case["uid"]), patient_id=str(case["patient"]))
            scored.append(row)
    if not scored:
        raise RuntimeError(f"no segmenter cases for split {split!r}")
    if scores_path is not None:
        temporary = scores_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(scored, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(scores_path)
    if dice_only:
        return {"n": len(scored), "dice": _mean(scored, "dice")}
    return {
        "n": len(scored),
        "dice": _mean(scored, "dice"),
        "iou": _mean(scored, "iou"),
        "hd95_mm": _mean(scored, "hd95_mm"),
        "diameter_mae_mm": _mean(scored, "diameter_abs_mm"),
        "volume_rel_pct": _mean(scored, "volume_rel_pct"),
    }


def iter_segmenter_cases(split: str):
    """Yield nodule-cache crops for ``split``. Training and validation only."""
    if split not in {"train", "val"}:
        raise ValueError("segmenter evaluation does not read the test split")
    from lungscope.data.splits import load_split
    from lungscope.preprocess.pipeline import load_nodule_cache, load_nodules

    patients = set(load_split(split)["patient_id"].astype(str))
    table = load_nodules()
    chosen = table[table["patient_id"].astype(str).isin(patients)]
    for row in chosen.itertuples():
        try:
            payload = load_nodule_cache(str(row.nodule_uid))
        except FileNotFoundError:
            continue
        yield {
            "nodule_uid": str(row.nodule_uid),
            "uid": str(row.nodule_uid),
            "patient": str(row.patient_id),
            "image": np.asarray(payload["image"]),
            "mask": np.asarray(payload["mask"]),
            "spacing_xyz": tuple(float(v) for v in np.asarray(payload["spacing_xyz"]).reshape(-1)[:3]),
            "origin_xyz": tuple(float(v) for v in np.asarray(payload.get("origin_xyz", (0.0, 0.0, 0.0))).reshape(-1)[:3]),
        }


def load_segmenter_config(path: Path | None = None) -> dict:
    from lungscope.settings import get_settings

    target = path or (get_settings().repo_root / "configs" / "segmenter.yaml")
    return yaml.safe_load(Path(target).read_text(encoding="utf-8"))
