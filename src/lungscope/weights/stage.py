"""Copy a run's best checkpoint into the weights staging directory.

``python -m lungscope.weights.stage <model> <run_dir>``

``run_dir`` holds ``best.pt`` and ``staging.json``. The json names the version and
carries architecture, preprocessing, metrics and thresholds. This command adds the
sha256 and the git commit, then writes

``$LUNGSCOPE_WEIGHTS_STAGING/<model>/<version>.pt``
``$LUNGSCOPE_WEIGHTS_STAGING/<model>/<version>.json``
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import torch


def staging_root() -> Path:
    """Where staged checkpoints wait to be downloaded. Not ``model_weights/``."""
    from lungscope.settings import get_settings

    settings = get_settings()
    if settings.lungscope_weights_staging is not None:
        return Path(settings.lungscope_weights_staging)
    return settings.repo_root / "storage" / "model_weights_staging"


def git_commit(repo: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return out.stdout.strip()


def _state_dict(blob):
    if isinstance(blob, dict) and "state_dict" in blob:
        return blob["state_dict"]
    return blob


def stage(model: str, run_dir: Path) -> Path:
    """Write ``<version>.pt`` and ``<version>.json``. Returns the pt path."""
    from lungscope.settings import get_settings

    run_dir = Path(run_dir)
    meta_path = run_dir / "staging.json"
    weights_path = run_dir / "best.pt"
    if not meta_path.is_file():
        raise FileNotFoundError(f"{meta_path} is missing")
    if not weights_path.is_file():
        raise FileNotFoundError(f"{weights_path} is missing")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    version = str(meta["version"])
    blob = torch.load(weights_path, map_location="cpu", weights_only=False)
    destination = staging_root() / model
    destination.mkdir(parents=True, exist_ok=True)
    pt_path = destination / f"{version}.pt"
    torch.save(_state_dict(blob), pt_path)
    digest = hashlib.sha256(pt_path.read_bytes()).hexdigest()
    record = {
        "version": version,
        "sha256": digest,
        "architecture": meta["architecture"],
        "preprocessing": meta["preprocessing"],
        "metrics": meta.get("metrics", {}),
        "thresholds": meta.get("thresholds", {}),
        "trained_on": meta.get("trained_on", ""),
        "git_commit": git_commit(get_settings().repo_root),
    }
    (destination / f"{version}.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return pt_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("detector", "segmenter", "classifier"))
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args(argv)
    path = stage(args.model, args.run_dir)
    print(f"staged {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
