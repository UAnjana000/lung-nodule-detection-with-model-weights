"""Step 11 local gate: layer4 is 8³, and masked_loss ignores missing labels."""

from __future__ import annotations

import torch

from lungscope.models.classifier import build_classifier, split_outputs
from lungscope.train.classifier import masked_loss


def test_summarize_scores_a_perfect_batch() -> None:
    from lungscope.eval.cls_metrics import summarize

    logits = torch.tensor(
        [
            [8.0, 0.0, 0.0, 8.0],
            [0.0, 8.0, 0.0, -8.0],
            [0.0, 0.0, 8.0, 8.0],
        ]
    )
    report = summarize(logits, ["ggo", "part_solid", "solid"], [1, 0, True])
    assert report["macro_f1"] == 1.0
    assert report["calc_auroc"] == 1.0
    assert report["confusion_matrix"] == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]


def test_layer4_of_a_64_cube_is_8_cubed() -> None:
    model = build_classifier()
    captured = {}

    def hook(_module, _inputs, output):
        captured["shape"] = tuple(output.shape)

    handle = model.layer4.register_forward_hook(hook)
    try:
        logits = model(torch.zeros(2, 2, 64, 64, 64))
    finally:
        handle.remove()
    assert captured["shape"] == (2, 512, 8, 8, 8)
    assert logits.shape == (2, 4)
    solidity, calcification = split_outputs(logits)
    assert solidity.shape == (2, 3)
    assert calcification.shape == (2,)
    assert torch.allclose(solidity.sum(dim=-1), torch.ones(2), atol=1e-5)


def test_masked_loss_is_zero_when_every_label_is_missing() -> None:
    model = build_classifier()
    logits = model(torch.randn(2, 2, 64, 64, 64))
    loss = masked_loss(logits, ["missing", "None"], [-1, "missing"], None, 1.0)
    assert float(loss.detach()) == 0.0
    assert not torch.isnan(loss)
    loss.backward()


def test_masked_loss_one_present_label_has_a_gradient() -> None:
    model = build_classifier()
    logits = model(torch.randn(2, 2, 64, 64, 64))
    loss = masked_loss(logits, [2, -1], ["None", "missing"], {"solidity": [1.0, 1.0, 1.0]}, 1.0)
    assert float(loss.detach()) > 0.0
    loss.backward()
    assert any(param.grad is not None and float(param.grad.abs().sum()) > 0 for param in model.parameters())


def test_default_classifier_cases_can_be_saved_with_cohort_identity(monkeypatch, tmp_path) -> None:
    import json

    import numpy as np
    import pandas as pd

    from lungscope.data import splits
    from lungscope.eval.cls_metrics import evaluate_classifier
    from lungscope.preprocess import pipeline

    class FixedClassifier(torch.nn.Module):
        def forward(self, inputs):
            return torch.tensor([[0.0, 0.0, 5.0, -5.0]], device=inputs.device)

    monkeypatch.setattr(splits, "load_split", lambda _: pd.DataFrame({"patient_id": ["patient-1"]}))
    monkeypatch.setattr(pipeline, "load_nodules", lambda: pd.DataFrame({
        "patient_id": ["patient-1", "other"], "nodule_uid": ["nodule-1", "other"],
        "solidity": ["solid", "ggo"], "calcification": ["absent", "present"],
    }))
    monkeypatch.setattr(pipeline, "load_nodule_cache", lambda _: {"image": np.zeros((64, 64, 64))})
    output = tmp_path / "predictions.json"
    evaluate_classifier(FixedClassifier(), "val", predictions_path=output)
    assert json.loads(output.read_text(encoding="utf-8")) == [
        {"nodule_uid": "nodule-1", "patient_id": "patient-1", "solidity": "solid",
         "calcification": "absent", "logits": [0.0, 0.0, 5.0, -5.0]},
    ]


def test_solidity_teacher_rejects_targets_outside_known_train_labels(monkeypatch, tmp_path) -> None:
    import json
    from types import SimpleNamespace

    import pytest

    from lungscope import settings
    from lungscope.data.detector_shards import sha256_file
    from lungscope.train.classifier import load_solidity_teacher

    split = tmp_path / "train.csv"
    split.write_text("patient_id\ntrain-patient\n", encoding="utf-8")
    monkeypatch.setattr(settings, "get_settings", lambda: SimpleNamespace(splits_dir=tmp_path))
    records = [{"uid": "known", "solidity": "solid"}, {"uid": "missing", "solidity": "missing"}]
    target_path = tmp_path / "teacher.json"
    payload = {"version": 1, "split": "train", "classes": ["ggo", "part_solid", "solid"],
               "train_split_sha256": sha256_file(split), "probabilities": {"known": [0.1, 0.2, 0.7]}}
    target_path.write_text(json.dumps(payload), encoding="utf-8")
    assert load_solidity_teacher(target_path, sha256_file(target_path), records) == payload["probabilities"]
    payload["probabilities"]["missing"] = [0.3, 0.3, 0.4]
    target_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="known frozen training cases"):
        load_solidity_teacher(target_path, sha256_file(target_path), records)
