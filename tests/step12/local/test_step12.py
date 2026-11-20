"""Step 12 local gate: Grad-CAM shape, target dependence, and weight dependence."""

from __future__ import annotations

import numpy as np
import torch

from lungscope.explain.gradcam import cam_inside_mask_ratio, compute_all_cams, compute_gradcam
from lungscope.models.classifier import build_classifier


def _input() -> torch.Tensor:
    torch.manual_seed(3)
    image = torch.zeros(1, 2, 64, 64, 64)
    image[:, :, 24:40, 24:40, 24:40] = 1.0
    image[:, 1] = image[:, 1] * 0.4
    return image


def test_cam_is_64_finite_and_in_unit_interval() -> None:
    model = build_classifier()
    cam = compute_gradcam(model, _input(), 2)
    assert cam.shape == (64, 64, 64)
    assert cam.dtype == np.float32
    assert np.isfinite(cam).all()
    assert float(cam.min()) >= 0.0
    assert float(cam.max()) <= 1.0
    assert model.training is False


def test_cams_for_two_targets_are_not_identical() -> None:
    model = build_classifier()
    cams = compute_all_cams(model, _input())
    assert set(cams) == {"ggo", "part_solid", "solid", "calcification"}
    assert not np.allclose(cams["ggo"], cams["solid"])


def test_reinitialised_weights_change_the_cam() -> None:
    torch.manual_seed(1)
    model = build_classifier()
    image = _input()
    before = compute_gradcam(model, image, 2)
    with torch.no_grad():
        for param in model.parameters():
            param.normal_()
    after = compute_gradcam(model, image, 2)
    left = before.reshape(-1)
    right = after.reshape(-1)
    if float(left.std()) == 0.0 or float(right.std()) == 0.0:
        correlation = 0.0
    else:
        correlation = float(np.corrcoef(left, right)[0, 1])
    assert correlation < 0.9


def test_activation_inside_a_dilated_mask() -> None:
    cam = np.zeros((16, 16, 16), dtype=np.float32)
    mask = np.zeros((16, 16, 16), dtype=bool)
    cam[8, 8, 8] = 1.0
    mask[8, 8, 8] = True
    assert cam_inside_mask_ratio(cam, mask, (1.0, 1.0, 1.0), dilate_mm=3) == 1.0
    far = np.zeros_like(mask)
    far[0, 0, 0] = True
    assert cam_inside_mask_ratio(cam, far, (1.0, 1.0, 1.0), dilate_mm=0) == 0.0
