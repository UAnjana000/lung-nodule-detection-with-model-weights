"""Detector training.

``python -m lungscope.train.detector --config configs/detector.yaml [--resume] [--tiny]``

``--tiny`` takes two steps on a 32³ patch with a ResNet-10 backbone. The full path reads
the detector cache: RAS NIfTI volumes and ``cccwhd`` boxes. Box centres in the cache are
RAS millimetres; FROC converts them with :func:`lungscope.eval.froc.ras_point_to_lps`.
Nodules marked by only 1–2 readers are not used as positive targets.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch

from monai.apps.detection.utils.detector_utils import check_input_images

from lungscope.data.detector_shards import sha256_file
from lungscope.eval.froc import ras_point_to_lps
from lungscope.models.detector import build_detector, detection_loss
from lungscope.train.common import (
    EpochRun,
    load_yaml,
    seed_training,
    training_device,
)

# A cropped box is kept only when every clipped edge is at least this many voxels and the
# clipped volume is at least this fraction of the original volume. Exactly one half is kept.
# See ``clip_boxes_to_patch``.
MIN_BOX_EDGE_VOXELS = 1.0
MIN_VISIBLE_FRACTION = 0.5
VISIBILITY_POLICY = "half_volume_min_edge_1"


def cccwhd_to_corners(box) -> list[float]:
    """``(cx, cy, cz, w, h, d)`` to ``(x1, y1, z1, x2, y2, z2)``."""
    cx, cy, cz, width, height, depth = [float(v) for v in box]
    return [
        cx - width / 2.0,
        cy - height / 2.0,
        cz - depth / 2.0,
        cx + width / 2.0,
        cy + height / 2.0,
        cz + depth / 2.0,
    ]


def _tiny_steps(steps: int) -> list[float]:
    torch.manual_seed(0)
    model = build_detector(
        {
            "backbone": "resnet10",
            "returned_layers": [1],
            "feature_map_scales": [1, 2],
            "base_anchor_shapes": [[8, 8, 8], [16, 16, 12]],
            "num_classes": 1,
        }
    )
    opt = torch.optim.SGD(model.network.parameters(), lr=1e-3, momentum=0.9)
    image = torch.rand(1, 1, 32, 32, 32)
    target = {
        "boxes": torch.tensor([[8.0, 8.0, 8.0, 20.0, 20.0, 16.0]]),
        "labels": torch.tensor([0]),
    }
    losses = []
    model.train()
    for _ in range(steps):
        output = model(image, [target])
        loss = detection_loss(output)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    return losses


def iter_detector_series(cache_dir: Path, *, split: str = "train", records=None, include_negatives=False):
    """Yield windowed RAS volumes for one split.

    The default is ``train``. Validation and test series are not training steps.
    A missing ``split`` field is not treated as training data.
    ``image`` is 3D ``(X, Y, Z)`` in the stored NIfTI axis order. ``boxes_cccwhd`` is the
    bundle centre/size form in that same voxel grid. Nodules marked by fewer than 3
    readers are not targets. The annotation field ``label`` is 1 for every nodule; the
    detector's single foreground class index is 0, so this iterator does not pass it through.
    """
    import nibabel as nib

    if records is None:
        records = detection_records(cache_dir, split)
    for image_path, meta in records:
        corners = []
        boxes_cccwhd = []
        centres_lps = []
        for box in meta.get("boxes", []):
            if int(box.get("n_readers", 3)) < 3:
                continue
            boxes_cccwhd.append([float(v) for v in box["box"]])
            corners.append(cccwhd_to_corners(box["box"]))
            if "center_xyz_mm_ras" in box:
                centres_lps.append(ras_point_to_lps(box["center_xyz_mm_ras"]).tolist())
        negative = not meta.get("boxes")
        if not corners and not (include_negatives and negative):
            continue
        array = np.asarray(nib.load(str(image_path)).dataobj, dtype=np.float32)
        lo, hi = meta.get("window", [-1024.0, 300.0])
        scaled = _window_unit(array, float(lo), float(hi))
        yield {
            "series_uid": meta["series_uid"],
            "split": str(split),
            "image": scaled,
            "boxes": corners,
            "boxes_cccwhd": boxes_cccwhd,
            "centres_lps": centres_lps,
            "negative": negative,
            "window": (float(lo), float(hi)),
        }


def detection_records(cache_dir: Path, split: str):
    from lungscope.data.splits import load_split

    if split not in {"train", "val"}:
        raise ValueError("detector training and selection support train and validation")
    patients = set(load_split(split)["patient_id"].astype(str))
    seen = set()
    for path in sorted(Path(cache_dir).glob("*.boxes.json")):
        meta = json.loads(path.read_bytes())
        if meta.get("split") != split:
            continue
        uid = meta["series_uid"]
        image_path = path.with_name(f"{uid}.nii.gz")
        if path.name != f"{uid}.boxes.json" or uid in seen or not image_path.is_file():
            raise ValueError(f"incomplete or inconsistent detector entry: {path}")
        if "patient_id" in meta and str(meta["patient_id"]) not in patients:
            raise ValueError(f"detector entry outside the frozen {split} split: {path}")
        seen.add(uid)
        yield image_path, meta


class DetectorShapeError(ValueError):
    """The array rank is not a 3D scan or an explicit ``(B, C, X, Y, Z)`` batch."""


def _window_unit(array: np.ndarray, lo: float, hi: float) -> np.ndarray:
    scaled = np.clip(np.asarray(array, dtype=np.float32), lo, hi)
    return (scaled - lo) / max(hi - lo, 1e-6)


def prepare_detector_image(image, *, device=None, channels: int = 1, layout: str = "auto") -> torch.Tensor:
    """Return a finite float32 ``(B, C, X, Y, Z)`` tensor that MONAI will accept.

    ``layout="auto"`` is what training calls:

    * 3D ``(X, Y, Z)`` is one scan. It becomes ``(1, 1, X, Y, Z)``.
    * 5D ``(B, C, X, Y, Z)`` is kept when ``C`` equals ``channels`` (the detector has one
      input channel). The batch size is left as it is.
    * 4D is rejected. A tensor such as ``(1, 192, 192, 80)`` is the missing-channel failure:
      the leading 1 can be read as a batch or as a channel, and those two readings are not
      the same tensor. Pass ``layout="channel_first"`` only when the caller knows the 4D
      array is ``(C, X, Y, Z)`` with ``C == channels``.

    Any other rank, a channel count other than ``channels``, a non-positive spatial size,
    or a non-finite value raises ``DetectorShapeError``. The accepted tensor is checked
    with ``check_input_images(..., spatial_dims=3)``, which requires rank 5.
    """
    if layout not in ("auto", "channel_first"):
        raise DetectorShapeError(
            f"layout must be 'auto' or 'channel_first', got {layout!r}. "
            "channel-last and batch-without-channel are not detector layouts."
        )
    tensor = torch.as_tensor(image)
    rank = int(tensor.ndim)
    if rank == 3:
        tensor = tensor.reshape(1, 1, int(tensor.shape[0]), int(tensor.shape[1]), int(tensor.shape[2]))
    elif rank == 4:
        if layout != "channel_first":
            raise DetectorShapeError(
                "4D detector input is ambiguous. "
                f"Got {tuple(tensor.shape)}. "
                "(1, X, Y, Z) can be a batch missing its channel — the shape that failed "
                "check_input_images as torch.Size([1, 192, 192, 80]) — or one channel-first "
                "scan. Pass a 3D (X, Y, Z) scan, a 5D (B, C, X, Y, Z) batch, or "
                "layout='channel_first' when the leading axis is definitely the channel."
            )
        if int(tensor.shape[0]) != int(channels):
            raise DetectorShapeError(
                "channel_first 4D input must be "
                f"({channels}, X, Y, Z); got {tuple(tensor.shape)}."
            )
        tensor = tensor.reshape(1, int(channels), int(tensor.shape[1]), int(tensor.shape[2]), int(tensor.shape[3]))
    elif rank == 5:
        if int(tensor.shape[1]) != int(channels):
            raise DetectorShapeError(
                f"5D detector input must be (B, {channels}, X, Y, Z); got {tuple(tensor.shape)}."
            )
    else:
        raise DetectorShapeError(
            f"detector input must be 3D, explicit channel-first 4D, or 5D; got ndim {rank} shape {tuple(tensor.shape)}."
        )
    if device is None:
        tensor = tensor.to(dtype=torch.float32)
    else:
        tensor = tensor.to(device=device, dtype=torch.float32)
    spatial = tuple(int(v) for v in tensor.shape[2:])
    if any(v <= 0 for v in spatial) or int(tensor.shape[0]) <= 0:
        raise DetectorShapeError(f"detector spatial sizes must be positive; got {tuple(tensor.shape)}.")
    if not bool(torch.isfinite(tensor).all()):
        raise DetectorShapeError(f"detector input contains non-finite values; shape {tuple(tensor.shape)}.")
    check_input_images(tensor, spatial_dims=3)
    return tensor


def _crop_patch(array: np.ndarray, center_xyz, size_xyz) -> tuple[np.ndarray, list[int]]:
    """Crop ``size_xyz`` around a voxel centre, padding the edge with zeros."""
    array = np.asarray(array)
    size = [int(v) for v in size_xyz]
    starts: list[int] = []
    slices = []
    pads = []
    for centre, length, count in zip(center_xyz, size, array.shape):
        start = int(round(float(centre) - length / 2.0))
        start = max(0, min(start, max(0, count - length)))
        end = min(count, start + length)
        starts.append(start)
        slices.append(slice(start, end))
        pads.append((0, length - (end - start)))
    patch = np.array(array[tuple(slices)], dtype=np.float32, copy=True, order="C")
    if any(pad[1] for pad in pads):
        patch = np.pad(patch, pads)
    return patch, starts


def clip_boxes_to_patch(boxes_corners, origin_xyz, patch_size) -> dict:
    """Move corner boxes into a crop and drop the ones the patch does not really contain.

    ``boxes_corners`` is ``(N, 6)`` ``(x1, y1, z1, x2, y2, z2)`` in the voxel axes of the
    array that was cropped. ``origin_xyz`` is the crop start from ``_crop_patch``.
    Subtracting it is the whole translation: patch voxel ``p`` is volume voxel ``p + origin``.

    Policy ``half_volume_min_edge_1``:

    * A non-finite coordinate, a non-positive edge, or a zero volume is an invalid box and
      is dropped.
    * The box is then clipped to ``[0, patch_size]`` on each axis.
    * It is kept only when every clipped edge is at least 1 voxel and the clipped volume
      is at least half the original volume. A nodule cut by the patch border is kept when
      it still meets that bar, and the stored box is the clipped one. A nodule that leaves
      less than half its volume inside the patch is excluded.
    * ``keep`` is the list of input indices that survived, in the same order as ``boxes``.
      Labels have to be indexed with ``keep``. Dropping a box drops its label with it.
    * An empty input returns an empty ``(0, 6)`` tensor. That is an empty target, not an error.
    """
    corners = np.asarray(boxes_corners, dtype=np.float64).reshape(-1, 6)
    origin = np.asarray(origin_xyz, dtype=np.float64).reshape(3)
    size = np.asarray([int(v) for v in patch_size], dtype=np.float64).reshape(3)
    kept_rows: list[list[float]] = []
    keep: list[int] = []
    dropped: list[dict] = []
    for index, row in enumerate(corners):
        if not np.isfinite(row).all():
            dropped.append({"index": index, "reason": "non-finite"})
            continue
        edges = row[3:] - row[:3]
        if np.any(edges <= 0):
            dropped.append({"index": index, "reason": "invalid dimensions"})
            continue
        original = float(np.prod(edges))
        shifted = np.concatenate([row[:3] - origin, row[3:] - origin])
        lo = np.maximum(shifted[:3], 0.0)
        hi = np.minimum(shifted[3:], size)
        clipped_edges = hi - lo
        if np.any(clipped_edges < MIN_BOX_EDGE_VOXELS):
            dropped.append({"index": index, "reason": "clipped edge below 1 voxel"})
            continue
        if float(np.prod(clipped_edges)) < MIN_VISIBLE_FRACTION * original:
            dropped.append({"index": index, "reason": "visible fraction below 0.5"})
            continue
        kept_rows.append([float(v) for v in (*lo, *hi)])
        keep.append(index)
    boxes = torch.tensor(kept_rows, dtype=torch.float32).reshape(-1, 6)
    return {"boxes": boxes, "keep": keep, "dropped": dropped, "policy": VISIBILITY_POLICY}


def voxel_xyz_to_ras_mm(point_xyz, affine) -> np.ndarray:
    """Stored-array voxel ``(x, y, z)`` to RAS millimetres. ``affine`` is the NIfTI affine."""
    point = np.asarray(point_xyz, dtype=np.float64).reshape(3)
    matrix = np.asarray(affine, dtype=np.float64)
    return matrix[:3, :3] @ point + matrix[:3, 3]


def patch_xyz_to_ras_mm(local_xyz, origin_xyz, affine) -> np.ndarray:
    """Patch voxel to RAS millimetres. Adds the crop origin before applying the affine."""
    absolute = np.asarray(local_xyz, dtype=np.float64).reshape(3) + np.asarray(origin_xyz, dtype=np.float64).reshape(3)
    return voxel_xyz_to_ras_mm(absolute, affine)


def _class_labels(labels, n_boxes: int, keep: list[int]) -> torch.Tensor:
    """Class index 0 for every kept box. Annotation ``label: 1`` is not a class index."""
    if labels is None:
        return torch.zeros(len(keep), dtype=torch.int64)
    values = np.asarray(labels).reshape(-1)
    if values.shape[0] != n_boxes:
        raise DetectorShapeError(
            f"labels and boxes must be the same length; got {values.shape[0]} labels and {n_boxes} boxes."
        )
    chosen = torch.as_tensor(values[keep], dtype=torch.int64)
    if chosen.numel() and (int(chosen.min()) < 0 or int(chosen.max()) > 0):
        raise DetectorShapeError(
            "the detector has one foreground class and its index is 0. "
            "The cache records label 1 on every nodule; that flag is not the class index."
        )
    return chosen


def _training_example(image, boxes_cccwhd, patch_size, labels=None, *, allow_negative=False) -> dict | None:
    """Windowed 3D scan plus ``cccwhd`` boxes -> one patch, or None when nothing is kept."""
    array = np.asarray(image)
    if array.ndim != 3:
        raise DetectorShapeError(
            f"a training scan is 3D (X, Y, Z) before the patch crop; got ndim {array.ndim} shape {array.shape}."
        )
    boxes = np.asarray(boxes_cccwhd, dtype=np.float64).reshape(-1, 6)
    if boxes.size == 0:
        if not allow_negative:
            return None
        patch, origin = _crop_patch(array, (np.asarray(array.shape) - 1) / 2, patch_size)
        return {
            "patch": patch, "origin": origin, "boxes": torch.empty((0, 6)),
            "labels": torch.empty((0,), dtype=torch.long), "keep": [], "dropped": [],
        }
    patch, origin = _crop_patch(array, boxes[0, :3], patch_size)
    corners = np.stack([cccwhd_to_corners(row) for row in boxes])
    clipped = clip_boxes_to_patch(corners, origin, patch.shape)
    if not clipped["keep"]:
        return None
    return {
        "patch": patch,
        "origin": origin,
        "boxes": clipped["boxes"],
        "keep": clipped["keep"],
        "dropped": clipped["dropped"],
        "labels": _class_labels(labels, len(boxes), clipped["keep"]),
    }


def run_training_step(
    model,
    optimizer,
    image,
    boxes_cccwhd,
    *,
    patch_size,
    device=None,
    labels=None,
    track_updates: bool = False,
    allow_negative: bool = False,
    augment=None,
) -> dict:
    """One crop, one prepared tensor, one optimizer step. Empty targets do not step."""
    example = _training_example(image, boxes_cccwhd, patch_size, labels, allow_negative=allow_negative)
    if example is None:
        return {
            "loss": None,
            "classification": None,
            "box_regression": None,
            "skipped": True,
            "n_boxes": 0,
            "keep": [],
            "reason": "empty annotations or no box retained the visibility minimum",
            "updated_parameters": 0,
        }
    if augment is not None:
        example = augment(example)
    if not allow_negative and not len(example["boxes"]):
        return {"skipped": True, "reason": "augmentation moved all boxes outside the patch"}
    tensor = prepare_detector_image(example["patch"], device=device)
    target = {
        "boxes": example["boxes"].to(device=tensor.device),
        "labels": example["labels"].to(device=tensor.device),
    }
    before = None
    if track_updates:
        before = {
            name: parameter.detach().clone()
            for name, parameter in model.network.named_parameters()
            if parameter.requires_grad
        }
    model.train()
    output = model(tensor, [target])
    classification = output.get("classification")
    regression = output.get("box_regression")
    loss = detection_loss(output)
    finite = torch.isfinite(loss)
    if classification is not None:
        finite = finite & torch.isfinite(classification)
    if regression is not None:
        finite = finite & torch.isfinite(regression)
    if not bool(finite):
        raise RuntimeError(
            "non-finite detector loss "
            f"classification={classification} box_regression={regression} total={loss}"
        )
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    updated = 0
    if before is not None:
        for name, parameter in model.network.named_parameters():
            if name in before and not torch.equal(before[name], parameter.detach()):
                updated += 1
    return {
        "loss": float(loss.detach()),
        "classification": float(classification.detach()) if torch.is_tensor(classification) else None,
        "box_regression": float(regression.detach()) if torch.is_tensor(regression) else None,
        "skipped": False,
        "n_boxes": int(len(example["keep"])),
        "keep": list(example["keep"]),
        "image_shape": tuple(int(v) for v in tensor.shape),
        "origin": [int(v) for v in example["origin"]],
        "updated_parameters": updated,
    }


def augment_detector_patch(example, config, plan, rng, spacing_xyz, window):
    """Apply an online draw to both a patch and its RAS-voxel boxes."""
    from scipy.ndimage import affine_transform, gaussian_filter

    from lungscope.augment.online import affine_from_parameters

    patch = example["patch"].transpose(2, 1, 0)
    boxes = example["boxes"].numpy()
    selectors = np.array(list(product([0, 1], repeat=3)), dtype=bool)
    points = np.where(selectors[None], boxes[:, None, 3:], boxes[:, None, :3])[..., ::-1]
    shape = np.asarray(patch.shape)
    if "flip" in plan:
        flip = config.transform("flip")
        for axis, name in enumerate(("prob_z", "prob_y", "prob_x")):
            if rng.random() < flip[name]:
                patch = np.flip(patch, axis)
                points[..., axis] = shape[axis] - 1 - points[..., axis]
    draws = {}
    for name in ("rotation", "zoom", "translation", "noise", "blur", "hu_shift"):
        params = config.transform(name, config.profile_for("detector"))
        if name in plan and rng.random() < params["prob"]:
            draws[name] = params
    if any(name in draws for name in ("rotation", "zoom", "translation")):
        degrees = draws.get("rotation", {}).get("max_deg", 0)
        zoom = draws.get("zoom", {"min": 1.0, "max": 1.0})
        shift = draws.get("translation", {}).get("max_vox", 0)
        spacing = np.asarray(spacing_xyz)[::-1]
        matrix, offset = affine_from_parameters(
            rng.uniform(-degrees, degrees), rng.uniform(zoom["min"], zoom["max"]),
            rng.uniform(-shift, shift, size=3) / spacing, (shape - 1) / 2, spacing,
        )
        patch = affine_transform(patch, matrix, offset, order=1, prefilter=False)
        points = (points - offset) @ np.linalg.inv(matrix).T
    scale = window[1] - window[0]
    if "noise" in draws:
        patch = patch + rng.normal(0.0, draws["noise"]["std_hu"] / scale, size=patch.shape)
    if "blur" in draws:
        blur = draws["blur"]
        patch = gaussian_filter(patch, rng.uniform(blur["sigma_vox_min"], blur["sigma_vox_max"]))
    if "hu_shift" in draws:
        shift = draws["hu_shift"]["max_hu"]
        patch = patch + rng.uniform(-shift, shift) / scale
    transformed = np.concatenate([points.min(1)[:, ::-1], points.max(1)[:, ::-1]], axis=1)
    clipped = clip_boxes_to_patch(transformed, (0, 0, 0), shape[::-1])
    return {
        **example, "patch": np.ascontiguousarray(np.clip(patch.transpose(2, 1, 0), 0, 1), dtype=np.float32),
        "boxes": clipped["boxes"],
        "labels": example["labels"][clipped["keep"]],
        "keep": [example["keep"][index] for index in clipped["keep"]],
    }


def run_detector_inference(model, image, boxes_cccwhd, *, patch_size, device=None, use_inferer: bool = False) -> dict:
    """Eval-mode forward on the same crop and tensor path as training.

    ``use_inferer=False`` runs the network on the prepared patch. Full-scan validation
    and the phantom pass ``use_inferer=True``, which uses the bundle sliding window
    (512×512×192, overlap 0.25) already set on the detector. There is no second
    function that builds its own image tensor.
    """
    example = _training_example(image, boxes_cccwhd, patch_size, labels=None)
    if example is None:
        return {"skipped": True, "n_boxes": 0, "detections": None, "image_shape": None}
    tensor = prepare_detector_image(example["patch"], device=device)
    model.eval()
    with torch.no_grad():
        detections = model(tensor, use_inferer=use_inferer)
    return {
        "skipped": False,
        "n_boxes": int(len(example["keep"])),
        "keep": list(example["keep"]),
        "image_shape": tuple(int(v) for v in tensor.shape),
        "origin": [int(v) for v in example["origin"]],
        "detections": detections,
        "use_inferer": use_inferer,
    }


def select_overfit_records(cache_dir: Path, n: int = 2) -> list[dict]:
    """The first ``n`` train series that contain a nodule marked by at least 3 readers."""
    chosen = []
    for path in sorted(cache_dir.glob("*.boxes.json")):
        meta = json.loads(path.read_text(encoding="utf-8"))
        if meta.get("split") != "train":
            continue
        positives = [box for box in meta.get("boxes", []) if int(box.get("n_readers", 0)) >= 3]
        if not positives:
            continue
        chosen.append({"path": path, "meta": meta, "positives": positives})
        if len(chosen) == n:
            break
    if len(chosen) < n:
        raise RuntimeError(
            f"need {n} training series that contain a nodule marked by >= 3 readers; found {len(chosen)}"
        )
    return chosen


def _is_production_scale(cfg: dict, patch_size) -> bool:
    backbone = str((cfg.get("arch_args") or {}).get("backbone", "resnet50"))
    return backbone == "resnet50" and tuple(int(v) for v in patch_size) == (192, 192, 80)


def overfit_two_scans(
    cfg: dict,
    cache_dir: Path,
    steps: int = 40,
    *,
    weights_path: Path | None = None,
    checkpoint_path: Path | None = None,
) -> dict:
    """Train on two cached series until the loss is timed.

    Patches are the configured size, not the whole scan. Every positive box on the scan
    is translated into that patch and clipped; boxes outside the visibility rule are
    dropped with their labels. ``passed`` is the step 09 rule: final loss below 20% of
    the first loss. A reduced backbone or patch reports ``scale="reduced"`` and does not
    stand in for the production 192×192×80 ResNet-50 run. ``weights_path`` strict-loads
    the published bundle before the first step.
    """
    import nibabel as nib

    from lungscope.data.splits import load_split
    from lungscope.models.detector import load_detector_checkpoint

    chosen = select_overfit_records(cache_dir, 2)
    selected_patients = {str(row["meta"]["patient_id"]) for row in chosen if "patient_id" in row["meta"]}
    if selected_patients and not selected_patients.issubset(set(load_split("train")["patient_id"].astype(str))):
        raise ValueError("detector overfit includes a patient outside the frozen training split")
    patch_size = tuple(int(v) for v in cfg.get("patch_size", (192, 192, 80)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_detector(cfg.get("arch_args")).to(device)
    if weights_path is not None:
        blob = torch.load(weights_path, map_location="cpu", weights_only=False)
        load_detector_checkpoint(model, blob)
        model.to(device)
    opt = torch.optim.SGD(
        model.network.parameters(),
        lr=float(cfg.get("lr", 1e-3)),
        momentum=0.9,
        weight_decay=float(cfg.get("weight_decay", 3e-5)),
    )
    samples = []
    for record in chosen:
        meta = record["meta"]
        path = record["path"]
        image_path = path.with_name(path.name.replace(".boxes.json", ".nii.gz"))
        array = np.asarray(nib.load(str(image_path)).dataobj)
        lo, hi = meta.get("window", [-1024.0, 300.0])
        scaled = _window_unit(array, float(lo), float(hi))
        boxes = [box["box"] for box in record["positives"]]
        samples.append((scaled, boxes, meta.get("series_uid")))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    losses: list[float] = []
    classification: list[float] = []
    regression: list[float] = []
    for step in range(int(steps)):
        image, boxes, _uid = samples[step % len(samples)]
        stats = run_training_step(model, opt, image, boxes, patch_size=patch_size, device=device)
        if stats["skipped"] or stats["loss"] is None:
            raise RuntimeError(
                "overfit patch kept no box. " + str(stats.get("reason", "the visibility rule excluded every target"))
            )
        losses.append(float(stats["loss"]))
        classification.append(float(stats["classification"]))
        regression.append(float(stats["box_regression"]))
        if step == 0 or (step + 1) % 5 == 0:
            print(
                f"  overfit step {step + 1}/{steps} loss={losses[-1]:.4f} "
                f"cls={classification[-1]:.4f} reg={regression[-1]:.4f}",
                flush=True,
            )
    ratio = losses[-1] / losses[0] if losses and losses[0] else 1.0
    report = {
        "steps": len(losses),
        "first": losses[0],
        "last": losses[-1],
        "ratio": ratio,
        "passed": bool(losses) and ratio < 0.2,
        "losses": losses,
        "classification": classification,
        "box_regression": regression,
        "scale": "production" if _is_production_scale(cfg, patch_size) else "reduced",
        "series_uids": [sample[2] for sample in samples],
        "initialized_from": str(weights_path) if weights_path is not None else "random",
    }
    if device.type == "cuda":
        report["gpu_peak_mib"] = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    if checkpoint_path is not None:
        target = Path(checkpoint_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": model.network.state_dict(),
                "metrics": {"loss": report["last"], "ratio": report["ratio"], "steps": report["steps"]},
            },
            target,
        )
        report["checkpoint"] = str(target)
    return report


def train(
    cfg: dict,
    *,
    resume: bool = False,
    tiny: bool = False,
    cache_dir: Path | None = None,
    max_steps: int | None = None,
    weights_path: Path | None = None,
    stop_after_epoch: int | None = None,
) -> dict:
    if tiny:
        losses = _tiny_steps(int(cfg.get("tiny_steps", 2)))
        return {"losses": losses, "scale": "reduced"}

    from lungscope.augment import get_augment_config
    from lungscope.augment.online import transform_plan
    from lungscope.models.detector import load_detector_checkpoint
    from lungscope.settings import get_settings

    cfg = {"epochs": 1, **cfg}
    patch_size = tuple(int(v) for v in cfg.get("patch_size", (192, 192, 80)))
    production = _is_production_scale(cfg, patch_size)
    if production and weights_path is None:
        weights_path = get_settings().bundles_dir / cfg.get("bundle", "lung_nodule_ct_detection") / "models/model.pt"
    device = training_device(cfg)
    seed = int(cfg.get("seed", 17))
    seed_training(seed)
    model = build_detector(cfg.get("arch_args")).to(device)
    opt = torch.optim.SGD(
        model.network.parameters(),
        lr=float(cfg.get("lr", 1e-3)),
        momentum=0.9,
        weight_decay=float(cfg.get("weight_decay", 3e-5)),
    )
    if cache_dir is not None:
        source = Path(cache_dir)
    else:
        from lungscope.config import get_config

        source = get_config().cache_dir("detector")
    limit = int(max_steps) if max_steps is not None else int(cfg.get("max_steps") or 0)
    end = int(cfg["epochs"])
    if stop_after_epoch is not None:
        end = min(end, stop_after_epoch)
    records = list(detection_records(source, "train"))
    if not records:
        raise RuntimeError("detector training found no cached training series")
    plan = transform_plan("detector", cfg.get("recipe", "none"))
    augment_cfg = get_augment_config()
    data = {
        "train": [{**meta, "bytes": path.stat().st_size} for path, meta in records],
        "initial_sha256": sha256_file(weights_path) if weights_path is not None else None,
        "augment": augment_cfg.raw if plan else None,
    }
    if weights_path is not None and not resume:
        load_detector_checkpoint(model, torch.load(weights_path, map_location="cpu", weights_only=False))
    corpus = validation_corpus(source) if production else None
    if corpus is not None:
        data["validation"] = corpus[1]
    run = EpochRun("detector", cfg, model.network, opt, data, resume=resume)
    interval = int(cfg.get("validate_every", 1))
    patience = int(cfg.get("patience", 2))
    if min(end, interval, patience) < 1:
        raise ValueError("invalid detector epoch or evaluation budget")
    image_shape = None
    for epoch in range(run.epoch + 1, end + 1):
        if run.best_epoch and run.epoch - run.best_epoch >= patience * interval:
            break
        rng = np.random.default_rng([seed, epoch])
        epoch_steps = 0
        losses, classifications, regressions = [], [], []
        complete = True
        for sample in iter_detector_series(source, records=records, include_negatives=production):
            if limit and run.step >= limit:
                complete = False
                break
            augmentation = None
            if plan:
                def augmentation(example):
                    return augment_detector_patch(
                        example, augment_cfg, plan, rng, cfg.get("spacing_xyz", (0.703125, 0.703125, 1.25)),
                        sample["window"],
                    )
            stats = run_training_step(
                model,
                opt,
                sample["image"],
                sample["boxes_cccwhd"],
                patch_size=patch_size,
                device=device,
                allow_negative=sample["negative"],
                track_updates=run.step == 0,
                augment=augmentation,
            )
            if stats["skipped"]:
                continue
            if run.step == 0:
                if not stats["updated_parameters"]:
                    raise RuntimeError("detector backward pass did not change any parameters")
                print(f"TRAIN_UPDATE detector {device} {stats['image_shape']} "
                      f"updated={stats['updated_parameters']} recipe={cfg.get('recipe', 'none')}", flush=True)
            run.step += 1
            epoch_steps += 1
            losses.append(stats["loss"])
            classifications.append(stats["classification"])
            regressions.append(stats["box_regression"])
            image_shape = stats["image_shape"]
            if epoch_steps == 1 or epoch_steps % 25 == 0:
                print(
                    f"  epoch {epoch}/{end} step {epoch_steps} loss={stats['loss']:.4f}",
                    flush=True,
                )
        if not complete:
            print(f"STEP_LIMIT {run.step}; mid-epoch training state is transient", flush=True)
            return {**run.metrics, "steps": run.step, "epochs_completed": run.epoch,
                    "loss": losses[-1] if losses else run.metrics.get("loss"),
                    "classification": classifications[-1] if classifications else run.metrics.get("classification"),
                    "box_regression": regressions[-1] if regressions else run.metrics.get("box_regression"),
                    "image_shape": image_shape, "scale": "production" if production else "reduced"}
        if not epoch_steps:
            raise RuntimeError("detector applied no optimizer updates")
        metrics = {
            "loss": float(np.mean(losses)),
            "classification": float(np.mean(classifications)),
            "box_regression": float(np.mean(regressions)),
            "epoch_steps": epoch_steps,
        }
        score = None
        if production and (epoch % interval == 0 or epoch == cfg["epochs"]):
            # Reuse the live network so validation never keeps two detector copies on the device.
            candidate = run.directory / f"epoch-{epoch:03d}.pt"
            torch.save(model.network.state_dict(), candidate)
            result = evaluate_split(
                source, cfg, candidate, corpus=corpus, live_model=model,
                prediction_dir=run.directory / "validation",
            )
            metrics["validation"] = result
            score = (result["sensitivity_at_1_fp"],)
        run.finish_epoch(epoch, metrics, score)
        if limit and run.step >= limit:
            break
    return {
        **run.metrics,
        "steps": run.step,
        "epochs_completed": run.epoch,
        "image_shape": image_shape,
        "scale": "production" if production else "reduced",
    }


def _prediction_centres(detections, affine, series_uid: str, *, include_boxes: bool = False) -> list[dict]:
    """MONAI boxes are ``(x1, y1, z1, x2, y2, z2)`` in the image voxel grid."""
    if not detections:
        return []
    found = detections[0]
    boxes = found["boxes"].detach().cpu().numpy()
    scores = found.get("labels_scores", found.get("label_scores"))
    if torch.is_tensor(scores):
        scores = scores.detach().cpu().numpy()
    else:
        scores = np.ones(len(boxes), dtype=np.float64)
    if include_boxes:
        detector_to_lps = np.asarray(affine, dtype=np.float64).copy()
        detector_to_lps[:2] *= -1
        box_affine = detector_to_lps.tolist()
    rows = []
    for box, score in zip(boxes, scores):
        centre = (np.asarray(box[:3], dtype=np.float64) + np.asarray(box[3:6], dtype=np.float64)) / 2.0
        lps = ras_point_to_lps(voxel_xyz_to_ras_mm(centre, affine))
        row = {"series_uid": series_uid, "score": float(score), "center_xyz": [float(v) for v in lps]}
        if include_boxes:
            row.update(box_voxel_xyz=box.tolist(), box_lps_affine=box_affine)
        rows.append(row)
    return rows


def evaluate_split(
    cache_dir: Path,
    cfg: dict,
    weights_path: Path,
    *,
    split: str = "val",
    resume_path: Path | None = None,
    prediction_dir: Path | None = None,
    on_checkpoint=None,
    restore_predictions=None,
    corpus=None,
    live_model=None,
    include_boxes: bool = False,
    validate_prediction=None,
) -> dict:
    """Validation FROC with optional voxel boxes in the prediction archive."""
    import nibabel as nib

    from lungscope.eval.froc import compute_froc
    from lungscope.models.detector import load_detector_checkpoint

    if split != "val":
        raise ValueError("detector checkpoint selection uses only validation")
    if resume_path is not None and prediction_dir is not None:
        raise ValueError("supply one prediction checkpoint destination")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records, corpus_digest = corpus if corpus is not None else validation_corpus(cache_dir)
    identity = {
        "split": split,
        "corpus_sha256": corpus_digest,
        "weights_sha256": sha256_file(weights_path),
        "preprocessing": {key: cfg.get(key) for key in ("arch_args", "window", "spacing_xyz")},
        "evaluator": {
            "detector.py": sha256_file(Path(__file__)),
            "froc.py": sha256_file(Path(__file__).parents[1] / "eval" / "froc.py"),
            "model": sha256_file(Path(__file__).parents[1] / "models" / "detector.py"),
            "monai": importlib.metadata.version("monai"),
            "torch": str(torch.__version__),
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        },
    }
    if include_boxes:
        identity["prediction_geometry"] = "center_lps_and_voxel_box_v1"
    identity = json.loads(json.dumps(identity))
    evaluation_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    if prediction_dir is not None:
        resume_path = Path(prediction_dir) / f"predictions-{evaluation_id}.json"
        if restore_predictions is not None:
            restore_predictions(resume_path)
    saved: dict[str, list] = {}
    if resume_path is not None:
        resume_path = Path(resume_path)
        if resume_path.is_file():
            previous = json.loads(resume_path.read_text(encoding="utf-8"))
            if previous.get("identity") != identity:
                raise ValueError(f"prediction checkpoint identity mismatch: {resume_path}")
            saved = dict(previous["predictions_by_scan"])
            if set(saved) - {meta["series_uid"] for _, meta in records}:
                raise ValueError("prediction checkpoint contains scans outside the verified corpus")
            if include_boxes and any("box_voxel_xyz" not in row or "box_lps_affine" not in row
                                     for rows in saved.values() for row in rows):
                raise ValueError("prediction checkpoint is missing required detector box geometry")
    model = live_model
    if model is not None:
        model.eval()
    added = False

    def persist():
        if resume_path is None:
            return
        resume_path.parent.mkdir(parents=True, exist_ok=True)
        temp = resume_path.with_suffix(".tmp")
        temp.write_text(
            json.dumps({"identity": identity, "predictions_by_scan": saved}, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        temp.replace(resume_path)
        if on_checkpoint is not None:
            on_checkpoint(resume_path)

    predictions: list[dict] = []
    truths: list[dict] = []
    ignores: list[dict] = []
    for n_scans, (image_path, meta) in enumerate(records, 1):
        uid = str(meta["series_uid"])
        for box in meta.get("boxes", []):
            if "center_xyz_mm_ras" not in box or "diameter_mm" not in box:
                continue
            item = {
                "series_uid": uid,
                "center_xyz": [float(v) for v in ras_point_to_lps(box["center_xyz_mm_ras"])],
                "diameter_mm": float(box["diameter_mm"]),
            }
            readers = int(box.get("n_readers", 0))
            if readers >= 3:
                truths.append(item)
            elif readers >= 1:
                ignores.append(item)
        if uid in saved:
            if validate_prediction is not None:
                validate_prediction(uid, saved[uid])
            predictions.extend(saved[uid])
            continue
        if model is None:
            model = build_detector(cfg.get("arch_args")).to(device)
            load_detector_checkpoint(model, torch.load(weights_path, map_location="cpu", weights_only=False))
            model.eval()
        image = nib.load(str(image_path))
        lo, hi = meta.get("window", cfg.get("window", [-1024.0, 300.0]))
        scaled = _window_unit(np.asarray(image.dataobj), float(lo), float(hi))
        tensor = prepare_detector_image(scaled, device=device)
        with torch.no_grad():
            detections = model(tensor, use_inferer=True)
        found = _prediction_centres(detections, np.asarray(image.affine), uid, include_boxes=include_boxes)
        if validate_prediction is not None:
            validate_prediction(uid, found)
        saved[uid] = found
        added = True
        predictions.extend(found)
        if n_scans == 1 or n_scans % 10 == 0:
            persist()
        if n_scans == 1 or n_scans % 10 == 0:
            print(f"  {split} {n_scans} scans, predictions={len(predictions)}", flush=True)
    if added:
        persist()
    scored = compute_froc(predictions, truths, ignores, scan_count=len(records))
    scored["split"] = split
    scored["weights"] = str(weights_path)
    scored["identity"] = identity
    scored["evaluation_id"] = evaluation_id
    at_one = scored["sensitivity_at"].get(1.0, scored["sensitivity"][3])
    scored["sensitivity_at_1_fp"] = at_one
    print(f"FROC {split} at 1 FP/scan = {at_one:.4f} scans={len(records)} truths={scored['n_truths']}", flush=True)
    return scored


def validation_corpus(cache_dir: Path) -> tuple[list, str]:
    """Fingerprint the actual validation images and annotations before inference."""
    from lungscope.settings import get_settings

    digest = hashlib.sha256()
    split_file = get_settings().repo_root / "splits" / "val.csv"
    digest.update(sha256_file(split_file).encode())
    records = list(detection_records(cache_dir, "val"))
    for image_path, meta in records:
        digest.update(hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).digest())
        digest.update(sha256_file(image_path).encode())
    if not records:
        raise ValueError("validation has no readable detector cases")
    return records, digest.hexdigest()


def benchmark_cached_subset(
    cache_dir: Path,
    cfg: dict,
    *,
    n_train: int = 2,
    n_steps: int = 4,
    weights_path: Path | None = None,
) -> dict:
    """Time volume loading, training steps, and one validation forward separately.

    Training steps use only ``split == "train"``. The forward uses the first
    validation series and the bundle sliding window. This does not train for an epoch.
    """
    import time

    import nibabel as nib

    from lungscope.models.detector import load_detector_checkpoint

    def _positive(meta: dict) -> list:
        return [box for box in meta.get("boxes", []) if int(box.get("n_readers", 0)) >= 3]

    train_rows = []
    val_rows = []
    for path in sorted(cache_dir.glob("*.boxes.json")):
        meta = json.loads(path.read_text(encoding="utf-8"))
        positives = _positive(meta)
        image_path = path.with_name(path.name.replace(".boxes.json", ".nii.gz"))
        if not positives or not image_path.is_file():
            continue
        kind = str(meta.get("split"))
        if kind == "train" and len(train_rows) < n_train:
            train_rows.append((image_path, meta, positives))
        elif kind == "val" and len(val_rows) < 1:
            val_rows.append((image_path, meta, positives))
    if len(train_rows) < 1 or len(val_rows) < 1:
        raise RuntimeError(
            f"benchmark needs a train series and a val series; found {len(train_rows)} and {len(val_rows)}"
        )

    def _read(image_path: Path, meta: dict) -> tuple[float, np.ndarray]:
        lo, hi = meta.get("window", [-1024.0, 300.0])
        started = time.perf_counter()
        array = np.asarray(nib.load(str(image_path)).dataobj)
        scaled = _window_unit(array, float(lo), float(hi))
        return time.perf_counter() - started, scaled

    load_seconds = []
    samples = []
    for image_path, meta, positives in train_rows:
        elapsed, scaled = _read(image_path, meta)
        load_seconds.append(elapsed)
        samples.append((scaled, [box["box"] for box in positives], meta.get("series_uid")))
        print(f"BENCH_LOAD split=train seconds={elapsed:.3f} series={meta.get('series_uid')}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    patch_size = tuple(int(v) for v in cfg.get("patch_size", (192, 192, 80)))
    model = build_detector(cfg.get("arch_args")).to(device)
    if weights_path is not None:
        load_detector_checkpoint(model, torch.load(weights_path, map_location="cpu", weights_only=False))
        model.to(device)
    opt = torch.optim.SGD(model.network.parameters(), lr=float(cfg.get("lr", 1e-3)), momentum=0.9)
    step_seconds = []
    for index in range(int(n_steps)):
        image, boxes, _uid = samples[index % len(samples)]
        if device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        stats = run_training_step(model, opt, image, boxes, patch_size=patch_size, device=device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        step_seconds.append(time.perf_counter() - started)
        print(f"BENCH_STEP index={index + 1} seconds={step_seconds[-1]:.3f} loss={stats['loss']}", flush=True)
        if stats["skipped"] or stats["loss"] is None:
            raise RuntimeError("benchmark train step kept no box")

    infer_seconds = []
    infer_shapes = []
    val_load_seconds = []
    for image_path, meta, _positives in val_rows:
        elapsed, scaled = _read(image_path, meta)
        val_load_seconds.append(elapsed)
        tensor = prepare_detector_image(scaled, device=device)
        model.eval()
        if device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.no_grad():
            model(tensor, use_inferer=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        infer_seconds.append(time.perf_counter() - started)
        print(
            f"BENCH_INFER seconds={infer_seconds[-1]:.3f} load_seconds={elapsed:.3f} shape={tuple(int(v) for v in tensor.shape)}",
            flush=True,
        )
        infer_shapes.append([int(v) for v in tensor.shape])
    return {
        "train_load_seconds": load_seconds,
        "train_step_seconds": step_seconds,
        "val_load_seconds": val_load_seconds,
        "val_infer_seconds": infer_seconds,
        "val_shapes": infer_shapes,
        "n_train_series": len(train_rows),
        "mean_train_load_s": float(np.mean(load_seconds)),
        "mean_train_step_s": float(np.mean(step_seconds)),
        "mean_val_infer_s": float(np.mean(infer_seconds)),
        "scale": "production" if _is_production_scale(cfg, patch_size) else "reduced",
    }


def match_phantom_spheres(predictions_lps, truths, *, tolerance_mm: float = 3.0) -> dict:
    """Match detections to phantom spheres. The 6 mm sphere may be missed.

    ``passed`` requires the 8 mm and 12 mm spheres, and no other diameter, to lie
    within ``tolerance_mm``. A missed 6 mm sphere is recorded and does not fail.
    """
    remaining = [dict(item) for item in predictions_lps]
    rows = []
    for truth in truths:
        centre = np.asarray(truth["center_xyz_mm"], dtype=np.float64)
        best_distance = None
        best_index = None
        for index, prediction in enumerate(remaining):
            distance = float(np.linalg.norm(np.asarray(prediction["center_xyz"], dtype=np.float64) - centre))
            if best_distance is None or distance < best_distance:
                best_distance = distance
                best_index = index
        hit = best_distance is not None and best_distance <= float(tolerance_mm)
        chosen = remaining.pop(best_index) if hit and best_index is not None else None
        rows.append(
            {
                "name": truth.get("name"),
                "diameter_mm": float(truth["diameter_mm"]),
                "distance_mm": best_distance,
                "hit": bool(hit),
                "score": None if chosen is None else chosen.get("score"),
            }
        )
    required = [row for row in rows if row["diameter_mm"] != 6.0]
    return {
        "tolerance_mm": float(tolerance_mm),
        "rows": rows,
        "passed": bool(required) and all(row["hit"] for row in required),
    }


def evaluate_phantom(cfg: dict, phantom_dir: Path, weights_path: Path) -> dict:
    """Run the strict-loaded bundle on the synthetic phantom and score centres in LPS mm."""
    import nibabel as nib

    from lungscope.io.load import load_scan
    from lungscope.models.detector import load_detector_checkpoint
    from lungscope.preprocess.pipeline import _ras_geometry

    phantom_dir = Path(phantom_dir)
    scan = load_scan(phantom_dir / "phantom.mhd")
    spacing = tuple(float(v) for v in cfg.get("spacing_xyz", (0.703125, 0.703125, 1.25)))
    array_zyx, affine_zyx = _ras_geometry(scan, spacing)
    canonical = nib.as_closest_canonical(nib.Nifti1Image(np.asarray(array_zyx), np.asarray(affine_zyx)))
    volume = np.asarray(canonical.dataobj, dtype=np.float32)
    affine = np.asarray(canonical.affine, dtype=np.float64)
    lo, hi = cfg.get("window", [-1024.0, 300.0])
    scaled = _window_unit(volume, float(lo), float(hi))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_detector(cfg.get("arch_args")).to(device)
    blob = torch.load(weights_path, map_location="cpu", weights_only=False)
    load_detector_checkpoint(model, blob)
    tensor = prepare_detector_image(scaled, device=device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model.eval()
    with torch.no_grad():
        detections = model(tensor, use_inferer=True)
    predictions = []
    if detections:
        found = detections[0]
        boxes = found["boxes"].detach().cpu().numpy()
        scores = found.get("labels_scores", found.get("label_scores"))
        if torch.is_tensor(scores):
            scores = scores.detach().cpu().numpy()
        else:
            scores = np.ones(len(boxes), dtype=np.float64)
        for box, score in zip(boxes, scores):
            centre = (np.asarray(box[:3], dtype=np.float64) + np.asarray(box[3:], dtype=np.float64)) / 2.0
            lps = ras_point_to_lps(voxel_xyz_to_ras_mm(centre, affine))
            predictions.append({"center_xyz": [float(v) for v in lps], "score": float(score)})
    truth = json.loads((phantom_dir / "truth.json").read_text(encoding="utf-8"))
    matched = match_phantom_spheres(predictions, truth["spheres"])
    matched["n_detections"] = len(predictions)
    matched["image_shape"] = tuple(int(v) for v in tensor.shape)
    matched["scale"] = "production" if _is_production_scale(cfg, cfg.get("patch_size", (192, 192, 80))) else "reduced"
    if device.type == "cuda":
        matched["gpu_peak_mib"] = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    return matched


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/detector.yaml"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after-epoch", type=int)
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--phantom", type=Path, default=None, help="phantom directory with phantom.mhd and truth.json")
    parser.add_argument("--weights", type=Path, default=None, help="bundle checkpoint for training or phantom evaluation")
    args = parser.parse_args(argv)
    cfg = load_yaml(args.config)
    if args.phantom is not None:
        if args.weights is None:
            raise SystemExit("phantom evaluation needs --weights")
        result = evaluate_phantom(cfg, args.phantom, args.weights)
        print("STEP09_PHANTOM " + json.dumps(result))
        return 0 if result["passed"] else 1
    print(train(cfg, resume=args.resume, tiny=args.tiny, weights_path=args.weights,
                stop_after_epoch=args.stop_after_epoch))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
