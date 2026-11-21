"""Detector training.

``python -m lungscope.train.detector --config configs/detector.yaml [--resume] [--tiny]``

``--tiny`` takes two steps on a 32³ patch with a ResNet-10 backbone. The full path reads
the detector cache: RAS NIfTI volumes and ``cccwhd`` boxes. Box centres in the cache are
RAS millimetres; FROC converts them with :func:`lungscope.eval.froc.ras_point_to_lps`.
Nodules marked by only 1–2 readers are not used as positive targets.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from monai.apps.detection.utils.detector_utils import check_input_images

from lungscope.eval.froc import ras_point_to_lps
from lungscope.models.detector import build_detector, detection_loss
from lungscope.train.common import (
    load_verified_checkpoint,
    load_yaml,
    restore_run,
    run_dir,
    save_checkpoint,
    sync_epoch,
    write_metrics,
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


def iter_detector_series(cache_dir: Path):
    """Yield windowed RAS volumes and their positive boxes. Skips the test split.

    ``image`` is 3D ``(X, Y, Z)`` in the stored NIfTI axis order. ``boxes_cccwhd`` is the
    bundle centre/size form in that same voxel grid. ``boxes`` is the corner form the
    detector consumes, still in full-volume voxels. Nodules marked by fewer than 3 readers
    are not targets. The annotation field ``label`` is 1 for every nodule; the detector's
    single foreground class index is 0, so this iterator does not pass ``label`` through.
    """
    import nibabel as nib

    for boxes_path in sorted(cache_dir.glob("*.boxes.json")):
        meta = json.loads(boxes_path.read_text(encoding="utf-8"))
        if str(meta.get("split")) == "test":
            continue
        image_path = boxes_path.with_name(boxes_path.name.replace(".boxes.json", ".nii.gz"))
        if not image_path.is_file():
            continue
        array = np.asarray(nib.load(str(image_path)).dataobj, dtype=np.float32)
        lo, hi = meta.get("window", [-1024.0, 300.0])
        scaled = _window_unit(array, float(lo), float(hi))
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
        if not corners:
            continue
        yield {
            "series_uid": meta["series_uid"],
            "image": scaled,
            "boxes": corners,
            "boxes_cccwhd": boxes_cccwhd,
            "centres_lps": centres_lps,
        }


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
    patch = np.asarray(array[tuple(slices)], dtype=np.float32)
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


def _training_example(image, boxes_cccwhd, patch_size, labels=None) -> dict | None:
    """Windowed 3D scan plus ``cccwhd`` boxes -> one patch, or None when nothing is kept."""
    array = np.asarray(image)
    if array.ndim != 3:
        raise DetectorShapeError(
            f"a training scan is 3D (X, Y, Z) before the patch crop; got ndim {array.ndim} shape {array.shape}."
        )
    boxes = np.asarray(boxes_cccwhd, dtype=np.float64).reshape(-1, 6)
    if boxes.size == 0:
        return None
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
) -> dict:
    """One crop, one prepared tensor, one optimizer step. Empty targets do not step."""
    example = _training_example(image, boxes_cccwhd, patch_size, labels)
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
    """The first ``n`` sorted series that contain a nodule marked by at least 3 readers."""
    chosen = []
    for path in sorted(cache_dir.glob("*.boxes.json")):
        meta = json.loads(path.read_text(encoding="utf-8"))
        positives = [box for box in meta.get("boxes", []) if int(box.get("n_readers", 0)) >= 3]
        if not positives:
            continue
        chosen.append({"path": path, "meta": meta, "positives": positives})
        if len(chosen) == n:
            break
    if len(chosen) < n:
        raise RuntimeError(
            f"need {n} detector series that contain a nodule marked by >= 3 readers; found {len(chosen)}"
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

    from lungscope.models.detector import load_detector_checkpoint

    chosen = select_overfit_records(cache_dir, 2)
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


def train(cfg: dict, *, resume: bool = False, tiny: bool = False, cache_dir: Path | None = None, max_steps: int | None = None) -> dict:
    if tiny:
        losses = _tiny_steps(int(cfg.get("tiny_steps", 2)))
        return {"losses": losses, "scale": "reduced"}

    patch_size = tuple(int(v) for v in cfg.get("patch_size", (192, 192, 80)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_detector(cfg.get("arch_args")).to(device)
    opt = torch.optim.SGD(
        model.network.parameters(),
        lr=float(cfg.get("lr", 1e-3)),
        momentum=0.9,
        weight_decay=float(cfg.get("weight_decay", 3e-5)),
    )
    run_name = str(cfg.get("run_name", "detector"))
    directory = run_dir(run_name)
    if resume:
        restore_run("detector", run_name, directory)
        if (directory / "last.pt").is_file():
            load_verified_checkpoint(directory / "last.pt", model.network, opt)
    if cache_dir is not None:
        source = Path(cache_dir)
    else:
        from lungscope.config import get_config

        source = get_config().cache_dir("detector")
    limit = int(max_steps) if max_steps is not None else int(cfg.get("max_steps") or 0)
    model.train()
    last = None
    last_cls = None
    last_reg = None
    image_shape = None
    step = 0
    saw_series = False
    stop = False
    for epoch in range(int(cfg.get("epochs", 1))):
        for sample in iter_detector_series(source):
            saw_series = True
            stats = run_training_step(
                model,
                opt,
                sample["image"],
                sample["boxes_cccwhd"],
                patch_size=patch_size,
                device=device,
            )
            if stats["skipped"]:
                continue
            step += 1
            last = stats["loss"]
            last_cls = stats["classification"]
            last_reg = stats["box_regression"]
            image_shape = stats["image_shape"]
            if limit and step >= limit:
                stop = True
                break
        metrics = {
            "loss": last,
            "classification": last_cls,
            "box_regression": last_reg,
            "epoch": epoch,
            "step": step,
        }
        if last is not None and not np.isfinite(last):
            raise RuntimeError(f"non-finite detector loss at epoch {epoch}: {last}")
        save_checkpoint(directory / "last.pt", model.network, opt, step, metrics)
        save_checkpoint(directory / "best.pt", model.network, None, step, metrics)
        write_metrics(directory, metrics)
        sync_epoch("detector", run_name, directory)
        if stop:
            break
    if not saw_series:
        raise RuntimeError("detector training found no cached series")
    return {
        "steps": step,
        "loss": last,
        "classification": last_cls,
        "box_regression": last_reg,
        "image_shape": image_shape,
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
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--phantom", type=Path, default=None, help="phantom directory with phantom.mhd and truth.json")
    parser.add_argument("--weights", type=Path, default=None, help="bundle checkpoint for the phantom run")
    args = parser.parse_args(argv)
    cfg = load_yaml(args.config)
    if args.phantom is not None:
        if args.weights is None:
            raise SystemExit("phantom evaluation needs --weights")
        result = evaluate_phantom(cfg, args.phantom, args.weights)
        print("STEP09_PHANTOM " + json.dumps(result))
        return 0 if result["passed"] else 1
    print(train(cfg, resume=args.resume, tiny=args.tiny))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
