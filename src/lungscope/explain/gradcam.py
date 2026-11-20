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
    model.eval()
    params = list(model.parameters())
    device = params[0].device if params else torch.device("cpu")
    tensor = torch.as_tensor(classifier_input, dtype=torch.float32, device=device)
    if tensor.ndim == 4:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim != 5:
        raise ValueError(f"classifier input must be (B, 2, 64, 64, 64), got {tuple(tensor.shape)}")
    activations: dict[str, torch.Tensor] = {}
    gradients: dict[str, torch.Tensor] = {}
    handles = []

    def forward_hook(_module, _inputs, output):
        activations["value"] = output

    def backward_hook(_module, _grad_in, grad_out):
        gradients["value"] = grad_out[0]

    try:
        handles.append(model.layer4.register_forward_hook(forward_hook))
        handles.append(model.layer4.register_full_backward_hook(backward_hook))
        with torch.enable_grad():
            with torch.autocast(device_type=tensor.device.type, enabled=False):
                logits = model(tensor)
                score = logits[:, int(target_index)].sum()
                model.zero_grad(set_to_none=True)
                score.backward()
        activation = activations["value"]
        gradient = gradients["value"]
        weights = gradient.mean(dim=(2, 3, 4), keepdim=True)
        cam = torch.relu((weights * activation).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=(64, 64, 64), mode="trilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        peak = cam.max()
        if float(peak) > 0:
            cam = cam / peak
        return cam.detach().clamp(0, 1).float().cpu().numpy().astype(np.float32)
    finally:
        for handle in handles:
            handle.remove()
        model.eval()


def compute_all_cams(model, classifier_input) -> dict[str, np.ndarray]:
    """One map per target: ggo, part_solid, solid, calcification."""
    return {name: compute_gradcam(model, classifier_input, index) for index, name in enumerate(TARGETS)}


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
