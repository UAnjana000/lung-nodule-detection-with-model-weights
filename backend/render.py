"""Render synchronized CT, mask outline and classifier CAM PNG slices."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion

from lungscope.explain.gradcam import TARGETS

PLANES = {"axial": 0, "coronal": 1, "sagittal": 2}


def load_array(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as data:
        return data["array"]


def slice_png(nodule_dir, plane, index, layer, target="solid", opacity=0.55) -> bytes:
    directory = Path(nodule_dir)
    if plane not in PLANES or layer not in {"ct", "mask", "cam"} or target not in TARGETS:
        raise ValueError("unknown plane, layer or CAM target")
    if not 0 <= opacity <= 1:
        raise ValueError("opacity must be between 0 and 1")
    axis = PLANES[plane]
    ct = load_array(directory / "ct.npz")
    if not 0 <= index < ct.shape[axis]:
        raise ValueError("slice index is outside the selected plane")

    def take(volume):
        if volume.shape != ct.shape:
            raise ValueError("board volumes do not share a grid")
        section = np.take(volume, index, axis=axis)
        return section if plane == "axial" else np.flip(section, axis=0)

    gray = np.clip((take(ct).astype(np.float32) + 1000) / 1400, 0, 1)
    rgb = np.repeat(gray[..., None], 3, axis=2)
    if layer == "mask":
        mask = take(load_array(directory / "mask.npz")).astype(bool)
        rgb[mask & ~binary_erosion(mask)] = (0.12, 0.86, 0.70)
    if layer == "cam":
        heat = np.clip(take(load_array(directory / f"cam_{target}.npz")), 0, 1)
        alpha = opacity * heat[..., None]
        colors = np.stack([np.minimum(heat * 3, 1), np.clip(heat * 3 - 1, 0, 1), np.zeros_like(heat)], axis=-1)
        rgb = rgb * (1 - alpha) + colors * alpha
    buffer = io.BytesIO()
    Image.fromarray(np.rint(rgb * 255).astype(np.uint8)).save(buffer, format="PNG")
    return buffer.getvalue()
