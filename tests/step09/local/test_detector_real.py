"""Real shard 0 and the published checkpoint. This does not train ResNet-50.

The NIfTI files stay under ``data/``, which is gitignored. A checkout without the
staged shard skips these tests.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import tarfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import torch

from lungscope.data.detector_shards import (
    annotation_is_complete,
    archives_for_series,
    extract_members,
    manifest_from_filenames,
    write_manifest,
)
from lungscope.models.detector import build_detector, compare_detector_checkpoint, load_detector_checkpoint
from lungscope.train.detector import _training_example, load_yaml, select_overfit_records, voxel_xyz_to_ras_mm

REPO = Path(__file__).resolve().parents[3]
PROBE = REPO / "data" / "work" / "detector_probe"
SHARD = PROBE / "shard_000.tar"
SHARD_SHA = "9751aa6ae4a5cfe97d8937b6b66255c29dc57e11a68536f6d5dd349053d48a30"
SHARD_BYTES = 1_385_246_720
WEIGHTS = REPO / "data" / "work" / "bundles" / "lung_nodule_ct_detection" / "models" / "model.pt"
BUNDLE_MD5 = "b2e732a7c2786e2f8398fa45293b1e73"
BUNDLE_DIR = REPO / "data" / "work" / "bundles" / "lung_nodule_ct_detection"


def _stage_c():
    path = REPO / "scripts" / "colab_stage_c.py"
    spec = importlib.util.spec_from_file_location("colab_stage_c_manifest", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _bundle_transforms(config: dict) -> list[dict]:
    found: list[dict] = []
    train = config.get("train")
    if isinstance(train, dict) and isinstance(train.get("preprocessing_transforms"), list):
        found.extend(train["preprocessing_transforms"])
    preprocessing = config.get("preprocessing")
    if isinstance(preprocessing, dict) and isinstance(preprocessing.get("transforms"), list):
        found.extend(preprocessing["transforms"])
    return found


def _window(config: dict) -> list[float]:
    for transform in _bundle_transforms(config):
        if transform.get("_target_") == "ScaleIntensityRanged":
            return [transform["a_min"], transform["a_max"]]
    raise AssertionError("bundle config has no ScaleIntensityRanged")


def _spacing(config: dict) -> list[float]:
    for transform in _bundle_transforms(config):
        if transform.get("_target_") == "Spacingd":
            return list(transform["pixdim"])
    raise AssertionError("bundle config has no Spacingd")


@pytest.fixture(scope="module")
def overfit_cache(tmp_path_factory):
    if not SHARD.is_file():
        pytest.skip("shard_000.tar is not staged")
    assert SHARD.stat().st_size == SHARD_BYTES
    cache = tmp_path_factory.mktemp("overfit-json")
    with tarfile.open(SHARD, "r") as handle:
        for member in handle.getmembers():
            if member.name.endswith(".boxes.json"):
                target = cache / Path(member.name).name
                target.write_bytes(handle.extractfile(member).read())
    return cache


def test_shard_manifest_puts_both_overfit_series_in_shard_zero(overfit_cache: Path) -> None:
    names = _stage_c().canonical_detector_filenames(REPO / "data" / "work")
    manifest = manifest_from_filenames(names)
    assert manifest["n_files"] == 1714
    assert manifest["n_series"] == 857
    split = [
        uid
        for uid, entry in manifest["series"].items()
        if entry["image"]["shard"] != entry["annotation"]["shard"]
    ]
    assert split == []
    chosen = select_overfit_records(overfit_cache, 2)
    uids = [record["meta"]["series_uid"] for record in chosen]
    assert uids[0].endswith("678666836860")
    assert uids[1].endswith("077826395208")
    archives = archives_for_series(manifest, uids)
    assert [item["shard"] for item in archives] == [0]
    members = archives[0]["members"]
    assert len(members) == 4
    write_manifest(PROBE / "shard_manifest.json", manifest)
    (PROBE / "overfit_series.json").write_text(
        json.dumps({"series_uids": uids, "members": members, "shard_bytes": SHARD_BYTES}) + "\n",
        encoding="utf-8",
    )


def test_real_nifti_affine_matches_cccwhd_and_the_visibility_rule(overfit_cache: Path) -> None:
    chosen = select_overfit_records(overfit_cache, 2)
    members = []
    for record in chosen:
        uid = record["meta"]["series_uid"]
        members.extend([f"{uid}.boxes.json", f"{uid}.nii.gz"])
    staged = overfit_cache / "volumes"
    extract_members(SHARD, staged, members, expected_sha256=SHARD_SHA)
    first, second = chosen
    for record in chosen:
        uid = record["meta"]["series_uid"]
        meta = annotation_is_complete(staged / f"{uid}.boxes.json", uid)
        image = nib.load(str(staged / f"{uid}.nii.gz"))
        assert image.ndim == 3
        assert tuple(int(v) for v in image.shape) == tuple(int(v) for v in meta["shape_xyz"])
        assert nib.aff2axcodes(image.affine) == ("R", "A", "S")
        assert list(meta["axcodes"]) == ["R", "A", "S"]
        spacing = np.linalg.norm(np.asarray(image.affine[:3, :3], dtype=np.float64), axis=0)
        assert spacing.tolist() == pytest.approx([0.703125, 0.703125, 1.25], rel=1e-4, abs=1e-4)
        assert [float(v) for v in meta["spacing_xyz"]] == pytest.approx(spacing.tolist(), rel=1e-4, abs=1e-4)
        linear = np.asarray(image.affine[:3, :3], dtype=np.float64)
        axis_for_world = [int(np.argmax(np.abs(linear[axis]))) for axis in range(3)]
        assert axis_for_world == [0, 1, 2]
        positives = [box for box in meta["boxes"] if int(box["n_readers"]) >= 3]
        for box in positives:
            centre = np.asarray(box["box"][:3], dtype=np.float64)
            assert np.all(centre > 0)
            assert np.all(centre < np.asarray(image.shape, dtype=np.float64))
            ras = voxel_xyz_to_ras_mm(centre, image.affine)
            recorded = np.asarray(box["center_xyz_mm_ras"], dtype=np.float64)
            distance = float(np.linalg.norm(ras - recorded))
            assert distance < float(box["diameter_mm"])

    primary = first["positives"]
    assert len(primary) == 2
    shape = tuple(int(v) for v in first["meta"]["shape_xyz"])
    boxes = [box["box"] for box in primary]
    example = _training_example(np.empty(shape, dtype=np.float32), boxes, (192, 192, 80))
    assert example is not None
    assert example["keep"] == [0]
    assert abs(float(boxes[0][0]) - float(boxes[1][0])) > 96

    assert sorted(int(box["n_readers"]) for box in second["meta"]["boxes"]) == [1, 2, 3]
    assert len(second["positives"]) == 1
    assert int(second["positives"][0]["n_readers"]) == 3


def test_bundle_checkpoint_matches_the_instantiated_retinanet() -> None:
    if not WEIGHTS.is_file():
        pytest.skip("bundle weights are not staged")
    train_cfg = json.loads((BUNDLE_DIR / "configs_train.json").read_text(encoding="utf-8"))
    infer_cfg = json.loads((BUNDLE_DIR / "configs_inference.json").read_text(encoding="utf-8"))
    local = load_yaml(REPO / "configs" / "detector.yaml")
    assert local["patch_size"] == train_cfg["patch_size"]
    assert local["spacing_xyz"] == _spacing(infer_cfg)
    assert local["window"] == _window(train_cfg)
    assert local["window"] == _window(infer_cfg)
    assert train_cfg["anchor_generator"]["base_anchor_shapes"] == infer_cfg["anchor_generator"]["base_anchor_shapes"]
    assert local["arch_args"]["base_anchor_shapes"] == train_cfg["anchor_generator"]["base_anchor_shapes"]
    assert local["arch_args"]["feature_map_scales"] == train_cfg["anchor_generator"]["feature_map_scales"]
    assert "[1,2]" in train_cfg["feature_extractor"]
    assert local["arch_args"]["returned_layers"] == [1, 2]
    assert local["arch_args"]["num_classes"] == train_cfg["network_def"]["num_classes"] == 1
    assert local["arch_args"]["conv1_t_stride"] == [2, 2, 1]
    assert local["arch_args"]["conv1_t_size"] == [7, 7, 7]
    assert local["arch_args"]["size_divisible"] == train_cfg["network_def"]["size_divisible"]
    assert local["arch_args"]["size_divisible"] == infer_cfg["size_divisible"]
    assert local["box_mode"] == "cccwhd"
    assert local["lr"] == pytest.approx(float(train_cfg["learning_rate"]) / 10.0)
    assert hashlib.md5(WEIGHTS.read_bytes()).hexdigest() == BUNDLE_MD5

    model = build_detector(local["arch_args"])
    blob = torch.load(WEIGHTS, map_location="cpu", weights_only=False)
    report = compare_detector_checkpoint(model, blob)
    PROBE.mkdir(parents=True, exist_ok=True)
    (PROBE / "checkpoint_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    assert report["partial_load"] is False
    assert report["missing"] == []
    assert report["unexpected"] == []
    assert report["mismatched"] == []
    assert report["compatible"] is True
    loaded = load_detector_checkpoint(model, blob)
    assert loaded["loaded_strict"] is True
    assert tuple(int(v) for v in model.network.size_divisible) == (16, 16, 8)
