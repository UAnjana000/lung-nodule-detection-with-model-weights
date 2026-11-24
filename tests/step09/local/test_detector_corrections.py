"""Regression tests for the detector shapes, boxes, and the reduced CPU training path.

A pass here is not the step 09 gate. The network is ResNet-10 on a 32³ patch.
The production run is ResNet-50 on a 192×192×80 patch and is not executed.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from monai.apps.detection.utils.detector_utils import check_input_images

from lungscope.data.detector_shards import (
    archives_for_series,
    extract_members,
    manifest_from_filenames,
    sha256_file,
)
from lungscope.models.detector import build_detector
from lungscope.train.common import CheckpointRejected, load_verified_checkpoint, save_checkpoint
from lungscope.train.detector import (
    DetectorShapeError,
    _crop_patch,
    _training_example,
    clip_boxes_to_patch,
    overfit_two_scans,
    patch_xyz_to_ras_mm,
    prepare_detector_image,
    run_detector_inference,
    run_training_step,
    select_overfit_records,
    train,
    voxel_xyz_to_ras_mm,
)

REPO = Path(__file__).resolve().parents[3]
TINY = {
    "backbone": "resnet10",
    "returned_layers": [1],
    "feature_map_scales": [1, 2],
    "base_anchor_shapes": [[8, 8, 8], [16, 16, 12]],
    "num_classes": 1,
}


def _load_script(name: str):
    path = REPO / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_three_dimensional_scan_becomes_the_monai_batch() -> None:
    image = torch.zeros(192, 192, 80)
    prepared = prepare_detector_image(image)
    assert prepared.shape == (1, 1, 192, 192, 80)
    assert prepared.dtype == torch.float32
    assert bool(torch.isfinite(prepared).all())
    check_input_images(prepared, spatial_dims=3)


def test_historical_missing_channel_shape_is_rejected() -> None:
    """``unsqueeze(0)`` on a 192×192×80 patch produced this 4D tensor and MONAI rejected it."""
    broken = torch.zeros(1, 192, 192, 80)
    with pytest.raises(DetectorShapeError, match="ambiguous"):
        prepare_detector_image(broken)
    blinded = broken[None, None]
    assert blinded.shape == (1, 1, 1, 192, 192, 80)
    with pytest.raises(ValueError, match="5-D"):
        check_input_images(blinded, spatial_dims=3)


def test_explicit_channel_first_and_five_dimensional_batches() -> None:
    channel_first = prepare_detector_image(torch.zeros(1, 8, 8, 8), layout="channel_first")
    assert channel_first.shape == (1, 1, 8, 8, 8)
    batch = torch.zeros(2, 1, 8, 9, 10)
    prepared = prepare_detector_image(batch)
    assert prepared.shape == (2, 1, 8, 9, 10)
    check_input_images(prepared, spatial_dims=3)
    with pytest.raises(DetectorShapeError):
        prepare_detector_image(torch.zeros(2, 3, 8, 8, 8))
    with pytest.raises(DetectorShapeError):
        prepare_detector_image(torch.zeros(1, 2, 8, 8, 8), layout="channel_first")
    with pytest.raises(DetectorShapeError):
        prepare_detector_image(torch.zeros(8, 8))
    with pytest.raises(DetectorShapeError):
        prepare_detector_image(torch.zeros(1, 1, 1, 8, 8, 8))
    with pytest.raises(DetectorShapeError):
        prepare_detector_image(torch.full((4, 4, 4), float("nan")))


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("side", ["low", "high"])
def test_each_patch_face_keeps_half_a_nodule_and_drops_less(axis: int, side: str) -> None:
    size = np.array([32, 40, 24], dtype=np.float64)
    center = size / 2.0
    extent = np.array([10.0, 10.0, 10.0])
    # Centre on the boundary: the clip keeps exactly half, which the policy allows.
    center[axis] = 0.0 if side == "low" else size[axis]
    corners = np.concatenate([center - extent / 2.0, center + extent / 2.0])
    kept = clip_boxes_to_patch(corners.reshape(1, 6), [0, 0, 0], size.tolist())
    assert kept["keep"] == [0]
    assert kept["policy"] == "half_volume_min_edge_1"
    # Move one more voxel out of the patch. Retained volume is 4/10, below one half.
    delta = -1.0 if side == "low" else 1.0
    outside = corners.copy()
    outside[axis] += delta
    outside[axis + 3] += delta
    dropped = clip_boxes_to_patch(outside.reshape(1, 6), [0, 0, 0], size.tolist())
    assert dropped["keep"] == []
    assert dropped["dropped"][0]["reason"] == "visible fraction below 0.5"


def test_invalid_empty_and_multiple_boxes_keep_their_indexes() -> None:
    corners = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 4.0, 4.0],
            [4.0, 4.0, 4.0, 12.0, 12.0, 10.0],
            [100.0, 4.0, 4.0, 110.0, 12.0, 10.0],
            [float("nan"), 0.0, 0.0, 2.0, 2.0, 2.0],
        ]
    )
    clipped = clip_boxes_to_patch(corners, [0, 0, 0], [32, 32, 16])
    assert clipped["keep"] == [1]
    assert clipped["boxes"].shape == (1, 6)
    empty = clip_boxes_to_patch(np.zeros((0, 6)), [0, 0, 0], [8, 8, 8])
    assert empty["boxes"].shape == (0, 6)
    assert empty["keep"] == []


def test_anisotropic_spacing_is_applied_after_the_crop_origin() -> None:
    affine = np.diag([0.703125, 0.703125, 1.25, 1.0])
    along_x = voxel_xyz_to_ras_mm((1.0, 0.0, 0.0), affine)
    along_z = voxel_xyz_to_ras_mm((0.0, 0.0, 1.0), affine)
    assert along_x[0] == pytest.approx(0.703125)
    assert along_z[2] == pytest.approx(1.25)
    assert along_x[0] != pytest.approx(along_z[2])
    moved = patch_xyz_to_ras_mm((1.0, 0.0, 0.0), (10.0, 0.0, 0.0), affine)
    assert moved[0] == pytest.approx(11.0 * 0.703125)
    volume = np.zeros((40, 30, 20), dtype=np.float32)
    _patch, origin = _crop_patch(volume, (0.0, 15.0, 10.0), (16, 16, 16))
    assert origin[0] == 0


def test_manifest_records_a_split_pair_and_refuses_a_bad_archive(tmp_path: Path) -> None:
    names = ["a.boxes.json", "a.nii.gz"]
    manifest = manifest_from_filenames(names, files_per_shard=1)
    archives = archives_for_series(manifest, ["a"])
    assert [item["shard"] for item in archives] == [0, 1]
    payload = {"series_uid": "a", "box_mode": "cccwhd", "boxes": [{"box": [1, 2, 3, 4, 5, 6]}]}
    member = tmp_path / "a.boxes.json"
    member.write_text(json.dumps(payload), encoding="utf-8")
    tar_path = tmp_path / "shard.tar"
    with __import__("tarfile").open(tar_path, "w") as handle:
        handle.add(member, arcname="a.boxes.json")
    digest = sha256_file(tar_path)
    dest = tmp_path / "out"
    with pytest.raises(RuntimeError, match="sha256"):
        extract_members(tar_path, dest, ["a.boxes.json"], expected_sha256="0" * 64)
    assert not (dest / "a.boxes.json").exists()
    first = extract_members(tar_path, dest, ["a.boxes.json"], expected_sha256=digest)
    second = extract_members(tar_path, dest, ["a.boxes.json"], expected_sha256=digest)
    assert first["extracted"] == ["a.boxes.json"]
    assert second["skipped"] == ["a.boxes.json"]


def test_checkpoint_rejection_does_not_load_or_accept_a_nan_metric(tmp_path: Path) -> None:
    model = torch.nn.Linear(2, 2)
    path = tmp_path / "last.pt"
    save_checkpoint(path, model, None, 1, {"loss": 1.25})
    load_verified_checkpoint(path, model)
    blob = torch.load(path, map_location="cpu", weights_only=False)
    blob["state_dict"]["weight"] = torch.zeros(3, 2)
    torch.save(blob, path)
    before = model.weight.detach().clone()
    with pytest.raises(CheckpointRejected):
        load_verified_checkpoint(path, model)
    assert torch.equal(before, model.weight.detach())
    blob = torch.load(tmp_path / "last.pt", map_location="cpu", weights_only=False)
    # The file now has the bad shape. Rewrite a matching state with a non-finite metric.
    good = model.state_dict()
    torch.save({"state_dict": good, "optimizer": None, "step": 1, "metrics": {"loss": float("nan")}}, path)
    with pytest.raises(CheckpointRejected, match="non-finite"):
        load_verified_checkpoint(path, model)


def test_guard_retries_only_transient_failures_and_refuses_keep() -> None:
    guard = _load_script("colab_guard.py")
    shape_error = "ValueError: got Tensor shape torch.Size([1, 192, 192, 80]) HTTP 403"
    assert guard.classify_remote_failure(shape_error) == "fatal"
    assert guard.decide_after_failure("fatal", 0, 2) == "stop"
    assert guard.classify_remote_failure("rateLimitExceeded 403") == "transient"
    assert guard.decide_after_failure("transient", 0, 1) == "retry"
    assert guard.decide_after_failure("transient", 1, 1) == "stop"
    assert guard.classify_remote_failure("non-finite detector loss nan") == "fatal"
    assert guard.classify_remote_failure("checkpoint incompatible: 4 missing") == "fatal"
    assert guard.decide_after_failure("unknown", 0, 2) == "stop"
    assert guard.runtime_exceeded(10.0, 0.0) is False
    assert guard.runtime_exceeded(11.0, 10.0) is True
    assert guard.spend_exceeded(94.40, 94.00, 0.30) is True
    assert guard.spend_exceeded(94.40, 94.20, 0.30) is False
    assert guard.parse_balance("Current balance: 94.40\nUsage rate: 1.94/hr") == pytest.approx(94.40)
    source = guard.training_kill_source("/tmp/job.pid")
    assert "killpg" in source
    assert "stop_session" not in source
    assert "unassign" not in source
    with pytest.raises(guard.RecoveryPolicyError):
        guard.validate_recovery_policy(
            keep=True, grace_seconds=0, max_runtime_seconds=60, max_units=0, retry_transient=0
        )
    with pytest.raises(guard.RecoveryPolicyError):
        guard.validate_recovery_policy(
            keep=False, grace_seconds=901, max_runtime_seconds=0, max_units=0, retry_transient=0
        )
    assert guard.main(["exec", "true", "--keep"]) == 1


def test_recorded_phantom_errors_are_not_one_translation() -> None:
    """A single missed offset would move every sphere by the same distance.

    The recorded distances are 2.72 mm, 4.88 mm and 2.65 mm. They are not equal,
    so the 12 mm miss is not a global coordinate translation. Reading a 12 mm
    box as centre-size instead of two corners moves the centre by about a quarter
    of the diameter, which is also larger than the 1.88 mm by which 4.88 exceeds 3.
    """
    recorded = (2.72, 4.88, 2.65)
    assert max(recorded) - min(recorded) > 1.0
    diameter_mm = 12.0
    spacing = 0.703125
    width_vox = diameter_mm / spacing
    # (cx, cy, cz, w, h, d) mistaken for (x1, y1, z1, x2, y2, z2):
    # computed centre x = (cx + w) / 2, error = (w - cx) / 2. With the centre at
    # the box middle of a width-sized box the error is width/4.
    mistaken_mm = (width_vox / 4.0) * spacing
    assert mistaken_mm == pytest.approx(diameter_mm / 4.0)
    assert mistaken_mm > 1.88
    lps = np.array([12.0, -4.0, 7.0])
    ras = np.array([-12.0, 4.0, 7.0])
    from lungscope.eval.froc import ras_point_to_lps

    assert ras_point_to_lps(ras).tolist() == pytest.approx(lps.tolist())
    from lungscope.train.detector import match_phantom_spheres

    truths = [
        {"name": "solid_8mm", "diameter_mm": 8.0, "center_xyz_mm": [0.0, 0.0, 0.0]},
        {"name": "ground_glass_12mm", "diameter_mm": 12.0, "center_xyz_mm": [30.0, 0.0, 0.0]},
        {"name": "calcified_6mm", "diameter_mm": 6.0, "center_xyz_mm": [60.0, 0.0, 0.0]},
    ]
    predictions = [
        {"center_xyz": [1.0, 0.0, 0.0], "score": 0.9},
        {"center_xyz": [32.0, 0.0, 0.0], "score": 0.8},
    ]
    matched = match_phantom_spheres(predictions, truths)
    assert matched["passed"] is True
    assert matched["rows"][2]["hit"] is False
    predictions[0]["center_xyz"] = [4.0, 0.0, 0.0]
    assert match_phantom_spheres(predictions, truths)["passed"] is False
    step = _load_script("colab_step09.py")
    assert step.main([]) == 2


def _write_scan(directory: Path, uid: str, boxes: list[dict], *, split: str = "train") -> None:
    import nibabel as nib

    array = np.zeros((48, 48, 48), dtype=np.int16)
    array[20:28, 20:28, 20:28] = 100
    affine = np.diag([0.703125, 0.703125, 1.25, 1.0])
    nib.save(nib.Nifti1Image(array, affine), directory / f"{uid}.nii.gz")
    meta = {
        "series_uid": uid,
        "split": split,
        "window": [-1024.0, 300.0],
        "box_mode": "cccwhd",
        "boxes": boxes,
    }
    (directory / f"{uid}.boxes.json").write_text(json.dumps(meta), encoding="utf-8")


def test_training_iterator_keeps_only_the_train_split(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Val and test series are present on disk and are not training steps."""
    cache = tmp_path / "cache"
    cache.mkdir()
    box = {"box": [24, 24, 24, 12, 12, 8], "n_readers": 3, "label": 1}
    _write_scan(cache, "train-scan", [box], split="train")
    _write_scan(cache, "val-scan", [box], split="val")
    _write_scan(cache, "test-scan", [box], split="test")
    _write_scan(cache, "blank-scan", [box])
    (cache / "blank-scan.boxes.json").write_text(
        json.dumps({"series_uid": "blank-scan", "boxes": [box]}),
        encoding="utf-8",
    )
    from lungscope.train.detector import iter_detector_series

    yielded = list(iter_detector_series(cache))
    assert [row["series_uid"] for row in yielded] == ["train-scan"]
    assert yielded[0]["split"] == "train"
    monkeypatch.setenv("LUNGSCOPE_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.delenv("RCLONE_CONFIG", raising=False)
    from lungscope.settings import reload_settings

    reload_settings()
    try:
        trained = train(
            {
                "arch_args": TINY,
                "patch_size": [32, 32, 32],
                "lr": 1e-3,
                "weight_decay": 0.0,
                "epochs": 1,
                "run_name": "split-filter",
            },
            cache_dir=cache,
            max_steps=5,
        )
    finally:
        monkeypatch.delenv("LUNGSCOPE_RUNS_DIR", raising=False)
        reload_settings()
    assert trained["steps"] == 1
    assert trained["scale"] == "reduced"


def test_reduced_overfit_train_and_inference_run_the_production_prep(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One real call each of the training functions. Scale is reduced, not production."""
    cache = tmp_path / "cache"
    cache.mkdir()
    box = {"box": [24, 24, 24, 12, 12, 8], "n_readers": 3, "label": 1}
    _write_scan(cache, "scan-a", [box, {"box": [28, 26, 24, 6, 6, 6], "n_readers": 3, "label": 1}])
    _write_scan(cache, "scan-b", [box])
    _write_scan(cache, "first-val", [box], split="val")
    _write_scan(cache, "empty", [])
    selected = select_overfit_records(cache, 2)
    assert [record["meta"]["series_uid"] for record in selected] == ["scan-a", "scan-b"]
    assert len(selected[0]["positives"]) == 2

    image = np.zeros((48, 48, 48), dtype=np.float32)
    model = build_detector(TINY)
    opt = torch.optim.SGD(model.network.parameters(), lr=1e-3, momentum=0.9)
    before = next(model.network.parameters()).detach().clone()
    empty = run_training_step(model, opt, image, [], patch_size=(32, 32, 32))
    assert empty["skipped"] is True and empty["n_boxes"] == 0
    assert torch.equal(before, next(model.network.parameters()).detach())

    both = run_training_step(
        model,
        opt,
        image,
        [[24, 24, 24, 12, 12, 8], [28, 26, 24, 6, 6, 6]],
        patch_size=(32, 32, 32),
        track_updates=True,
    )
    assert both["skipped"] is False
    assert both["keep"] == [0, 1]
    assert both["image_shape"] == (1, 1, 32, 32, 32)
    assert both["n_boxes"] == 2
    assert np.isfinite(both["loss"])
    assert np.isfinite(both["classification"])
    assert np.isfinite(both["box_regression"])
    assert both["updated_parameters"] > 0
    check_input_images(torch.zeros(*both["image_shape"]), spatial_dims=3)

    example = _training_example(image, [[24, 24, 24, 8, 8, 8], [200, 24, 24, 8, 8, 8]], (32, 32, 32))
    assert example is not None and example["keep"] == [0]

    inferred = run_detector_inference(
        model, image, [[24, 24, 24, 12, 12, 8]], patch_size=(32, 32, 32)
    )
    assert inferred["skipped"] is False
    assert inferred["image_shape"] == (1, 1, 32, 32, 32)
    assert isinstance(inferred["detections"], list)

    cfg = {
        "arch_args": TINY,
        "patch_size": [32, 32, 32],
        "lr": 1e-3,
        "weight_decay": 0.0,
        "epochs": 1,
        "run_name": "detector-preflight",
    }
    overfit = overfit_two_scans(cfg, cache, steps=1)
    assert overfit["scale"] == "reduced"
    assert overfit["steps"] == 1
    assert np.isfinite(overfit["losses"][0])
    assert np.isfinite(overfit["classification"][0])
    assert np.isfinite(overfit["box_regression"][0])
    assert overfit["passed"] is False

    monkeypatch.setenv("LUNGSCOPE_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.delenv("RCLONE_CONFIG", raising=False)
    from lungscope.settings import reload_settings

    reload_settings()
    try:
        trained = train(cfg, cache_dir=cache, max_steps=1)
    finally:
        monkeypatch.delenv("LUNGSCOPE_RUNS_DIR", raising=False)
        reload_settings()
    assert trained["scale"] == "reduced"
    assert trained["steps"] == 1
    assert trained["image_shape"] == (1, 1, 32, 32, 32)
    assert np.isfinite(trained["loss"])
    assert np.isfinite(trained["classification"])
    assert np.isfinite(trained["box_regression"])
def test_retained_detector_box_uses_the_same_lps_mapping_as_its_centre():
    import numpy as np
    import torch
    from lungscope.train.detector import _prediction_centres

    affine = np.array([[0, -1.5, 0, 20], [0.5, 0, 0, 40], [0, 0, 2, -12], [0, 0, 0, 1]], dtype=float)
    detections = [{"boxes": torch.tensor([[1, 2, 3, 7, 6, 5]]), "labels_scores": torch.tensor([0.75])}]
    original = _prediction_centres(detections, affine, "series")[0]
    with_box = _prediction_centres(detections, affine, "series", include_boxes=True)[0]
    assert {key: with_box[key] for key in original} == original
    assert set(original) == {"series_uid", "center_xyz", "score"}
    centre_h = np.array([4, 4, 4, 1])
    assert np.allclose((np.asarray(with_box["box_lps_affine"]) @ centre_h)[:3], with_box["center_xyz"])
