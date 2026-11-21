"""Step 09 Gate E on one Colab L4.

Restores the train and validation detector shards, scores the published bundle on the
validation split, fine-tunes for the configured epoch count on the training split, then
scores that checkpoint on the same validation split. The test split is not read.
Checkpoints are copied to Drive after every epoch by ``train``.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from colab_step09 import restore_detector_sequential  # noqa: E402


def _jsonable(result: dict) -> dict:
    out = dict(result)
    keyed = out.get("sensitivity_at")
    if isinstance(keyed, dict):
        out["sensitivity_at"] = {str(key): value for key, value in keyed.items()}
    return out


def _publish(name: str, result: dict) -> None:
    from colab_stage_c import _rclone

    path = Path("/tmp") / name
    path.write_text(json.dumps(_jsonable(result), indent=2) + "\n", encoding="utf-8")
    print(name, json.dumps(_jsonable(result)), flush=True)
    _rclone("copy", str(path), "gdrive:lungscope/runs/detector/gate-e/", check=False)


def main() -> int:
    from lungscope.config import get_config
    from lungscope.settings import get_settings
    from lungscope.train.detector import evaluate_phantom, evaluate_split, load_yaml, train

    settings = get_settings()
    config = get_config()
    cfg = load_yaml(settings.repo_root / "configs" / "detector.yaml")
    cfg["run_name"] = "gate-e"
    det_dir = config.cache_dir("detector")

    print("== Gate E 1/5 restoring train+val detector shards ==", flush=True)
    restore_detector_sequential(det_dir)

    print("== Gate E 2/5 bundle ==", flush=True)
    bundle = subprocess.run(
        [sys.executable, str(settings.repo_root / "scripts" / "download_bundle.py")],
        cwd=str(settings.repo_root),
        check=False,
    )
    if bundle.returncode != 0:
        print(f"GATE_E_BUNDLE_RC={bundle.returncode}", flush=True)
        return bundle.returncode
    weights = settings.bundles_dir / "lung_nodule_ct_detection" / "models" / "model.pt"

    print("== Gate E 3/5 baseline validation FROC ==", flush=True)
    baseline = evaluate_split(det_dir, cfg, weights, split="val")
    _publish("baseline_froc.json", baseline)

    print("== Gate E 4/5 fine-tune on the training split ==", flush=True)
    trained = train(cfg, resume=True, cache_dir=det_dir, weights_path=weights)
    print("GATE_E_TRAIN " + json.dumps({k: trained[k] for k in trained if k != "image_shape"}), flush=True)
    tuned_path = settings.runs_dir / "gate-e" / "best.pt"
    if not tuned_path.is_file():
        print(f"GATE_E_CHECKPOINT_MISSING {tuned_path}", flush=True)
        return 1

    print("== Gate E 5/5 fine-tuned validation FROC ==", flush=True)
    finetuned = evaluate_split(det_dir, cfg, tuned_path, split="val")
    _publish("finetuned_froc.json", finetuned)

    base_score = float(baseline["sensitivity_at_1_fp"])
    tuned_score = float(finetuned["sensitivity_at_1_fp"])
    winner = "finetuned" if tuned_score >= base_score else "baseline"
    winner_path = tuned_path if winner == "finetuned" else weights
    summary = {
        "baseline_at_1_fp": base_score,
        "finetuned_at_1_fp": tuned_score,
        "winner": winner,
        "winner_path": str(winner_path),
        "threshold": 0.80,
        "meets_threshold": max(base_score, tuned_score) >= 0.80,
    }
    _publish("summary.json", summary)
    print("GATE_E_SUMMARY " + json.dumps(summary), flush=True)

    phantom_dir = Path("/tmp/phantom")
    subprocess.run(
        [sys.executable, str(settings.repo_root / "scripts" / "make_phantom.py"), "--out", str(phantom_dir)],
        cwd=str(settings.repo_root),
        check=True,
    )
    phantom = evaluate_phantom(cfg, phantom_dir, winner_path)
    _publish("phantom.json", phantom)
    print("GATE_E_PHANTOM " + json.dumps(_jsonable(phantom)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
