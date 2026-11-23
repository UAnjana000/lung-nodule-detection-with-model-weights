"""Small CPU fixtures that exercise the production epoch loops."""

import copy
import json
import subprocess
import time

import nibabel as nib
import numpy as np
import pandas as pd
import pytest
import torch

from lungscope.data.splits import load_split
from lungscope.settings import reload_settings
from lungscope.train import classifier, detector, segmenter
from lungscope.train.common import _rclone_copyto, apply_optimizer_step, backward_training_loss, update_parameters


@pytest.fixture
def training_root(tmp_path, monkeypatch):
    monkeypatch.setenv("LUNGSCOPE_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("LUNGSCOPE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("RCLONE_CONFIG", str(tmp_path / "absent-rclone.conf"))
    reload_settings()
    yield tmp_path
    monkeypatch.undo()
    reload_settings()


def equal_state(a, b):
    if torch.is_tensor(a):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            equal_state(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for left, right in zip(a, b):
            equal_state(left, right)
    else:
        assert a == b


def test_checkpoint_upload_retries_process_timeout_once(tmp_path, monkeypatch):
    source = tmp_path / "last.pt"
    source.write_bytes(b"checkpoint")
    configuration = tmp_path / "rclone.conf"
    configuration.touch()
    monkeypatch.setenv("RCLONE_CONFIG", str(configuration))
    attempts, delays = [], []

    def timed_process(command, *, capture_output, text, timeout):
        attempts.append((command, timeout))
        if len(attempts) == 1:
            raise subprocess.TimeoutExpired(command, timeout)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(subprocess, "run", timed_process)
    monkeypatch.setattr(time, "sleep", delays.append)
    _rclone_copyto(source, "gdrive:fixture/last.pt")
    assert len(attempts) == 2 and attempts[0] == attempts[1]
    assert attempts[0][1] == 120 and delays == [5]
    assert "--checksum" in attempts[0][0]


def test_accumulated_gradient_matches_short_final_batch():
    torch.manual_seed(17)
    batched = torch.nn.Linear(2, 1)
    accumulated = copy.deepcopy(batched)
    optimizer = torch.optim.SGD(accumulated.parameters(), lr=0.01)
    reference = torch.optim.SGD(batched.parameters(), lr=0.01)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    inputs = torch.tensor([[1.0, 2.0], [0.5, -1.0], [2.0, 0.0]])
    targets = torch.tensor([[0.0], [2.0], [1.0]])
    for indices in (slice(0, 2), slice(2, 3)):
        batch, labels = inputs[indices], targets[indices]
        loss = torch.nn.functional.mse_loss(batched(batch), labels)
        update_parameters(loss, reference, scaler)
        for index, (sample, label) in enumerate(zip(batch, labels)):
            loss = torch.nn.functional.mse_loss(accumulated(sample), label)
            backward_training_loss(loss, optimizer, scaler, reset=index == 0, divisor=len(batch))
        assert apply_optimizer_step(optimizer, scaler, inspect=True)
    for actual, expected in zip(accumulated.parameters(), batched.parameters()):
        torch.testing.assert_close(actual, expected)


def test_segmenter_crop_mix_preserves_order_and_exact_quotas():
    order = np.array([2, 5, 1, 4, 0, 3, 6])
    original = np.array([True, True, False, False, False, False, True])
    indices = segmenter._sample_crop_mix(order, original, original_count=2, crop_count=5)
    assert indices.tolist() == [2, 5, 1, 4, 0]
    indices = segmenter._sample_crop_mix(order, original, original_count=2, crop_count=3)
    assert indices.tolist() == [2, 1, 0]


def compare_resume(trainer, cfg, root, **kwargs):
    cfg = {**cfg, "device": "cpu", "epochs": 2, "seed": 17}
    resumed_cfg = {**cfg, "run_name": "resumed"}
    trainer({**cfg, "run_name": "uninterrupted"}, **kwargs)
    first = trainer(resumed_cfg, stop_after_epoch=1, **kwargs)
    with pytest.raises(RuntimeError, match="lineage mismatch"):
        trainer({**resumed_cfg, "seed": 34}, resume=True, **kwargs)
    final = trainer(resumed_cfg, resume=True, **kwargs)
    assert 0 < first["steps"] < final["steps"]
    ref, resumed = [
        torch.load(root / "runs" / run / "last.pt", weights_only=False, map_location="cpu")
        for run in ("uninterrupted", "resumed")
    ]
    assert ref["metrics"] == resumed["metrics"]
    assert ref["metrics"]["epoch"] == 2
    for key in ("state_dict", "optimizer", "scheduler", "scaler", "step"):
        equal_state(ref[key], resumed[key])
    assert torch.equal(ref["rng"]["torch"], resumed["rng"]["torch"])
    return first, final


def test_detector_epoch_resume(training_root):
    cache = training_root / "detector"
    cache.mkdir()
    image = np.full((48, 48, 48), -850, dtype=np.int16)
    image[19:29, 19:29, 19:29] = 40
    meta = {
        "series_uid": "train-fixture", "split": "train", "boxes": [
            {"box": [24, 24, 24, 12, 12, 12], "n_readers": 3},
        ],
    }
    nib.save(nib.Nifti1Image(image, np.eye(4)), cache / "train-fixture.nii.gz")
    (cache / "train-fixture.boxes.json").write_text(json.dumps(meta), encoding="utf-8")
    compare_resume(detector.train, {
        "patch_size": [32, 32, 32], "recipe": "mix",
        "arch_args": {"backbone": "resnet10", "returned_layers": [1], "feature_map_scales": [1, 2],
                      "base_anchor_shapes": [[8, 8, 8], [16, 16, 12]]},
    }, training_root, cache_dir=cache)


@pytest.mark.parametrize("task, options", [
    pytest.param("segmenter", {}, id="segmenter"),
    pytest.param("segmenter", {"radial_jitter": True, "near_jitter": {"radius_mm": 1.0, "fraction": 0.75}},
                 id="segmenter-near-jitter"),
    pytest.param("segmenter", {"gradient_accumulation": 2, "updates_per_epoch": 3}, id="segmenter-accumulation"),
    pytest.param("segmenter", {"online_translation_max_vox": 0.0}, id="segmenter-translation-cap"),
    pytest.param("classifier", {}, id="classifier"),
])
def test_nodule_epoch_resume(training_root, task, options):
    cache = training_root / "data" / "processed" / "nodules"
    cache.mkdir(parents=True)
    grid = np.ogrid[:40, :40, :40]
    mask = sum((axis - 20) ** 2 for axis in grid) <= 36
    rows = []
    for split in ("train", "val"):
        patients = load_split(split).patient_id.iloc[:3]
        for index, (patient, label) in enumerate(zip(patients, ("ggo", "part_solid", "solid"))):
            uid = f"{split}-{index}"
            image = np.where(mask, -600 + 400 * index, -850).astype(np.int16)
            np.savez(cache / f"{uid}.npz", image=image, mask=mask, spacing_xyz=np.ones(3))
            rows.append({"patient_id": patient, "nodule_uid": uid, "solidity": label, "calcification": bool(index == 2)})
    pd.DataFrame(rows).to_parquet(training_root / "data" / "nodules.parquet")
    arch = (
        {"init_filters": 8, "blocks_down": [1, 1], "blocks_up": [1]}
        if task == "segmenter" else {"widen_factor": 0.125, "conv1_t_size": 3}
    )
    trainer = segmenter.train if task == "segmenter" else classifier.train
    first, final = compare_resume(trainer, {"input_size": 24, "arch_args": arch, "recipe": "mix",
                                         "jitter_mm": 3, "updates_per_epoch": 2, **options}, training_root)
    if "gradient_accumulation" in options:
        assert first["steps"] == 2 and final["steps"] == 4
        assert final["epoch_updates"] == 2 and final["epoch_crops"] == 3
