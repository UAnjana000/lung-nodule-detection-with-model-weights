"""Step 09 local gate: the hand-made FROC example, and a weights round trip.

The remote half (overfit, phantom, validation sensitivity) needs the detector cache and a GPU.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from lungscope.eval.froc import FP_PER_SCAN, LPS_TO_RAS, compute_froc, ras_point_to_lps

REPO = Path(__file__).resolve().parents[3]
SCAN = "hand-scan"

# Walked by hand, one scan, scores high to low:
#   0.9 at truth 1 -> hit,  0 FP, sens 1/3
#   0.8 at truth 2 -> hit,  0 FP, sens 2/3
#   0.7 on the ignore -> nothing
#   0.6 in empty lung -> FP, 1 FP, sens 2/3
#   0.5 at truth 3 -> hit,  1 FP, sens 1
# Sensitivity at an FP rate is the best sensitivity whose FP/scan is still at or below it.
HAND_SENSITIVITY = [2.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0, 1.0, 1.0, 1.0, 1.0]


def _hand_example():
    truths = [
        {"series_uid": SCAN, "center_xyz": (0.0, 0.0, 0.0), "diameter_mm": 10.0},
        {"series_uid": SCAN, "center_xyz": (30.0, 0.0, 0.0), "diameter_mm": 10.0},
        {"series_uid": SCAN, "center_xyz": (60.0, 0.0, 0.0), "diameter_mm": 10.0},
    ]
    ignores = [{"series_uid": SCAN, "center_xyz": (90.0, 0.0, 0.0), "diameter_mm": 10.0}]
    predictions = [
        {"series_uid": SCAN, "score": 0.9, "center_xyz": (0.0, 0.0, 0.0)},
        {"series_uid": SCAN, "score": 0.8, "center_xyz": (30.0, 1.0, 0.0)},
        {"series_uid": SCAN, "score": 0.7, "center_xyz": (90.0, 0.0, 0.0)},
        {"series_uid": SCAN, "score": 0.6, "center_xyz": (140.0, 0.0, 0.0)},
        {"series_uid": SCAN, "score": 0.5, "center_xyz": (60.0, 0.0, 0.0)},
    ]
    return predictions, truths, ignores


def test_froc_hand_example_three_truths_one_ignore_five_predictions() -> None:
    predictions, truths, ignores = _hand_example()
    assert len(truths) == 3 and len(ignores) == 1 and len(predictions) == 5
    result = compute_froc(predictions, truths, ignores)
    assert result["fp_per_scan"] == list(FP_PER_SCAN)
    assert result["sensitivity"] == pytest.approx(HAND_SENSITIVITY)
    assert result["n_scans"] == 1
    assert result["n_truths"] == 3


def test_ras_centres_match_lps_truths_only_after_conversion() -> None:
    """Detector boxes are RAS. ``LPS_TO_RAS`` is diag(-1, -1, 1) and its own inverse."""
    lps = np.array([12.0, -5.0, 7.0])
    ras = LPS_TO_RAS @ lps
    assert ras.tolist() == pytest.approx([-12.0, 5.0, 7.0])
    assert ras_point_to_lps(ras).tolist() == pytest.approx(lps.tolist())
    truth = [{"series_uid": "s", "center_xyz": lps.tolist(), "diameter_mm": 8.0}]
    converted = compute_froc(
        [{"series_uid": "s", "score": 1.0, "center_xyz": ras_point_to_lps(ras).tolist()}],
        truth,
        [],
    )
    raw = compute_froc(
        [{"series_uid": "s", "score": 1.0, "center_xyz": ras.tolist()}],
        truth,
        [],
    )
    assert converted["sensitivity"][0] == pytest.approx(1.0)
    assert raw["sensitivity"][0] == pytest.approx(0.0)


def test_publish_rejects_a_bad_sha_and_does_not_write_the_manifest() -> None:
    import subprocess
    import sys

    weights = REPO / "model_weights" / "detector"
    pt = weights / "badsha.pt"
    meta = weights / "badsha.json"
    manifest = REPO / "model_weights" / "MANIFEST.json"
    pt.write_bytes(b"not-a-real-checkpoint")
    meta.write_text(json.dumps({"sha256": "0" * 64, "architecture": {}, "preprocessing": {}}), encoding="utf-8")
    try:
        proc = subprocess.run(
            [sys.executable, str(REPO / "scripts" / "publish_weights.py"), "--register", "detector", "badsha"],
            cwd=REPO,
            capture_output=True,
            text=True,
        )
        assert proc.returncode != 0
        assert not manifest.is_file()
    finally:
        pt.unlink(missing_ok=True)
        meta.unlink(missing_ok=True)


def test_stage_register_and_load_round_trip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The manifest alone rebuilds the model. Empty data and runs directories are not read."""
    monkeypatch.setenv("LUNGSCOPE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("LUNGSCOPE_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("LUNGSCOPE_WEIGHTS_STAGING", str(tmp_path / "staging"))
    (tmp_path / "data").mkdir()
    (tmp_path / "runs").mkdir()
    from lungscope.settings import reload_settings

    reload_settings()
    from lungscope.models.segmenter import build_segmenter
    from lungscope.weights.registry import load_weights
    from lungscope.weights.stage import stage

    arch = {"init_filters": 8, "blocks_down": (1, 1), "blocks_up": (1,)}
    model = build_segmenter(arch)
    run = tmp_path / "run"
    run.mkdir()
    torch.save({"state_dict": model.state_dict()}, run / "best.pt")
    (run / "staging.json").write_text(
        json.dumps(
            {
                "version": "localtest",
                "architecture": {
                    "builder": "segmenter",
                    "arch_args": {"init_filters": 8, "blocks_down": [1, 1], "blocks_up": [1]},
                },
                "preprocessing": {"window": [-1000, 400], "size": 96},
                "metrics": {"dice": 1.0},
                "thresholds": {},
                "trained_on": "synthetic",
            }
        ),
        encoding="utf-8",
    )
    staged = stage("segmenter", run)
    published = REPO / "model_weights" / "segmenter"
    manifest = REPO / "model_weights" / "MANIFEST.json"
    try:
        shutil.copy(staged, published / "localtest.pt")
        shutil.copy(staged.with_suffix(".json"), published / "localtest.json")
        import subprocess
        import sys

        proc = subprocess.run(
            [sys.executable, str(REPO / "scripts" / "publish_weights.py"), "--register", "segmenter", "localtest"],
            cwd=REPO,
            check=True,
            capture_output=True,
            text=True,
        )
        assert "registered" in proc.stdout
        entry = json.loads(manifest.read_text(encoding="utf-8"))["segmenter"]["versions"]["localtest"]
        for key in ("sha256", "architecture", "preprocessing", "metrics", "git_commit"):
            assert key in entry
        loaded, preprocessing = load_weights("segmenter")
        assert preprocessing["size"] == 96
        probe = torch.zeros(1, 1, 16, 16, 16)
        with torch.no_grad():
            left = model(probe)
            right = loaded(probe)
        assert torch.allclose(left, right)
    finally:
        (published / "localtest.pt").unlink(missing_ok=True)
        (published / "localtest.json").unlink(missing_ok=True)
        manifest.unlink(missing_ok=True)
        reload_settings()


def test_tiny_detector_step_returns_a_finite_loss() -> None:
    from lungscope.train.detector import _tiny_steps

    losses = _tiny_steps(1)
    assert len(losses) == 1
    assert np.isfinite(losses[0])
