"""Grad-CAM on the classifier's ``layer4``. `ARCHITECTURE.md` section 3.4.

The map is computed with gradients on and autocast off. The model is left in eval mode.
Hooks are removed in a ``finally`` even when the backward pass fails.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_dilation

TARGETS = ("ggo", "part_solid", "solid", "calcification")


def compute_gradcam(model, classifier_input, target_index) -> np.ndarray:
    """One ``(64, 64, 64)`` float32 map in ``0..1`` for ``target_index`` 0..3."""
    return classifier_cams(model, classifier_input, [int(target_index)])[1][TARGETS[int(target_index)]]


def classifier_cams(model, classifier_input, indices=(0, 1, 2, 3)) -> tuple[torch.Tensor, dict]:
    """Use one classifier forward for the logits and selected target maps."""
    model.eval()
    device = next(model.parameters(), torch.empty(0)).device
    tensor = torch.as_tensor(classifier_input, dtype=torch.float32, device=device)
    if tensor.ndim == 4:
        tensor = tensor.unsqueeze(0)
    if tuple(tensor.shape) != (1, 2, 64, 64, 64):
        raise ValueError(f"classifier input must be (B, 2, 64, 64, 64), got {tuple(tensor.shape)}")
    indices = tuple(indices) if indices is not None else None
    if indices is not None and (not indices or any(not 0 <= index < len(TARGETS) for index in indices)):
        raise ValueError("Grad-CAM target is outside the classifier outputs")
    activations = []

    def forward_hook(_module, _inputs, output):
        activations.append(output)

    handle = model.layer4.register_forward_hook(forward_hook)
    try:
        with torch.enable_grad(), torch.autocast(device_type=device.type, enabled=False):
            logits = model(tensor.detach().requires_grad_(True))
            if indices is None:
                indices = (int(logits[0, :3].argmax()),)
            activation = activations[0]
            maps = {}
            for offset, index in enumerate(indices, 1):
                gradient = torch.autograd.grad(logits[0, index], activation, retain_graph=offset < len(indices))[0]
                with torch.no_grad():
                    weights = gradient.mean(dim=(2, 3, 4), keepdim=True)
                    cam = torch.relu((weights * activation).sum(dim=1, keepdim=True))
                    cam = F.interpolate(cam, size=(64, 64, 64), mode="trilinear", align_corners=False)[0, 0]
                    cam = cam - cam.min()
                    peak = cam.max()
                    if float(peak) > 0:
                        cam = cam / peak
                    maps[TARGETS[index]] = cam.clamp(0, 1).float().cpu().numpy()
            return logits.detach(), maps
    finally:
        handle.remove()
        model.eval()


def compute_all_cams(model, classifier_input) -> dict[str, np.ndarray]:
    """One map per target: ggo, part_solid, solid, calcification."""
    return classifier_cams(model, classifier_input)[1]


def cam_inside_mask_ratio(cam, mask, spacing, dilate_mm: float = 3.0) -> float:
    """Share of the activation that falls inside ``mask`` dilated by ``dilate_mm``.

    ``spacing`` is ``(x, y, z)`` millimetres. ``cam`` and ``mask`` are ``(Z, Y, X)``.
    """
    heat = np.asarray(cam, dtype=np.float64)
    total = float(heat.sum())
    if total <= 0:
        return 0.0
    spacing_zyx = np.asarray(spacing, dtype=np.float64)[::-1]
    radius = np.maximum(0, np.round(dilate_mm / np.maximum(spacing_zyx, 1e-6))).astype(int)
    zz, yy, xx = np.ogrid[
        -radius[0] : radius[0] + 1,
        -radius[1] : radius[1] + 1,
        -radius[2] : radius[2] + 1,
    ]
    structure = (zz * spacing_zyx[0]) ** 2 + (yy * spacing_zyx[1]) ** 2 + (xx * spacing_zyx[2]) ** 2
    structure = structure <= dilate_mm**2
    dilated = binary_dilation(np.asarray(mask).astype(bool), structure=structure)
    return float(heat[dilated].sum() / total)
