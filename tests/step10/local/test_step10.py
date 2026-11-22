"""Step 10 local gate: SegResNet crops, measurement metrics, and a tiny training step."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn

from lungscope.eval.seg_metrics import crop_with_jitter, evaluate_segmenter, pair_metrics
from lungscope.models.segmenter import build_segmenter


def _sphere(shape: int, radius: float) -> np.ndarray:
    grid = np.ogrid[:shape, :shape, :shape]
    centre = (shape - 1) / 2.0
    return (grid[0] - centre) ** 2 + (grid[1] - centre) ** 2 + (grid[2] - centre) ** 2 <= radius**2


def test_segmenter_accepts_a_96_cube() -> None:
    model = build_segmenter({"init_filters": 8, "blocks_down": (1, 1), "blocks_up": (1,)})
    output = model(torch.zeros(1, 1, 96, 96, 96))
    assert output.shape == (1, 1, 96, 96, 96)


def test_jitter_stays_inside_the_128_cube() -> None:
    rng = np.random.default_rng(0)
    image = np.zeros((128, 128, 128), dtype=np.float32)
    mask = np.zeros_like(image, dtype=bool)
    for _ in range(30):
        cropped, cropped_mask = crop_with_jitter(image, mask, 96, 8.0, 1.0, rng)
        assert cropped.shape == (96, 96, 96)
        assert cropped_mask.shape == (96, 96, 96)


def test_radial_jitter_keeps_aligned_crops_within_eight_mm() -> None:
    image = np.arange(32**3).reshape((32,) * 3)
    rng = np.random.default_rng(5)
    distances = []
    for _ in range(100):
        crop, alignment = crop_with_jitter(image, image, 8, 8.0, 1.0, rng, radial=True)
        start = np.unravel_index(crop[0, 0, 0], image.shape)
        distances.append(float(np.linalg.norm(np.asarray(start) - 12)))
        assert np.array_equal(crop, alignment)
    assert 7 < max(distances) <= 8


def test_identical_masks_have_perfect_overlap_and_zero_measurement_error() -> None:
    mask = _sphere(32, 6)
    metrics = pair_metrics(mask, mask, (1.0, 1.0, 1.0))
    assert metrics["dice"] == 1.0
    assert metrics["iou"] == 1.0
    assert metrics["hd95_mm"] == 0.0
    assert metrics["diameter_abs_mm"] == 0.0
    assert metrics["volume_rel_pct"] == 0.0


def test_evaluate_segmenter_scores_a_crop_with_its_real_geometry() -> None:
    mask = _sphere(96, 8)

    class Oracle(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bias = nn.Parameter(torch.zeros(1))

        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            positive = torch.as_tensor(mask, dtype=inputs.dtype, device=inputs.device)
            logits = torch.where(positive > 0, torch.full_like(inputs[:, :1], 8.0), torch.full_like(inputs[:, :1], -8.0))
            return logits + self.bias * 0.0

    image = np.where(mask, 20.0, -900.0).astype(np.float32)
    report = evaluate_segmenter(
        Oracle(),
        "val",
        cases=[{"image": image, "mask": mask, "spacing_xyz": (1.0, 1.0, 1.0), "origin_xyz": (0.0, 0.0, 0.0)}],
    )
    assert report["dice"] > 0.99
    assert report["diameter_mae_mm"] == 0.0
    assert report["volume_rel_pct"] == 0.0


def test_tiny_segmenter_loss_falls() -> None:
    from lungscope.train.segmenter import _tiny_steps

    losses = _tiny_steps(4)
    assert all(np.isfinite(value) for value in losses)
    assert losses[-1] < losses[0]


def test_default_segmenter_cases_can_be_saved_with_cohort_identity(monkeypatch, tmp_path) -> None:
    import json

    from lungscope.data import splits
    from lungscope.preprocess import pipeline

    shape = (8, 8, 8)
    monkeypatch.setattr(splits, "load_split", lambda _: pd.DataFrame({"patient_id": ["patient-1"]}))
    monkeypatch.setattr(pipeline, "load_nodules", lambda: pd.DataFrame({
        "patient_id": ["patient-1", "other"], "nodule_uid": ["nodule-1", "other"],
    }))
    monkeypatch.setattr(pipeline, "load_nodule_cache", lambda _: {
        "image": np.zeros(shape), "mask": np.ones(shape), "spacing_xyz": (1.0, 1.0, 1.0),
    })
    output = tmp_path / "scores.json"
    evaluate_segmenter(nn.Identity(), "val", input_size=8, dice_only=True, scores_path=output)
    assert json.loads(output.read_text(encoding="utf-8")) == [
        {"dice": 1.0, "nodule_uid": "nodule-1", "patient_id": "patient-1"},
    ]
