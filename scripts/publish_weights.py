#!/usr/bin/env python3
"""Register a downloaded checkpoint in ``model_weights/MANIFEST.json``.

Standard library only. ``python scripts/publish_weights.py --register <model> <version>``
checks ``model_weights/<model>/<version>.pt`` against the sha256 in the sibling json,
then sets that version active. The git commit recorded is this checkout's HEAD.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WEIGHTS = REPO / "model_weights"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return out.stdout.strip()


def register(model: str, version: str) -> None:
    directory = WEIGHTS / model
    pt_path = directory / f"{version}.pt"
    meta_path = directory / f"{version}.json"
    if not pt_path.is_file():
        raise SystemExit(f"missing {pt_path}")
    if not meta_path.is_file():
        raise SystemExit(f"missing {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    digest = _sha256(pt_path)
    expected = str(meta.get("sha256", ""))
    if digest != expected:
        raise SystemExit(f"sha256 mismatch for {pt_path.name}")
    for key in ("architecture", "preprocessing"):
        if key not in meta:
            raise SystemExit(f"{meta_path.name} has no {key}")

    manifest_path = WEIGHTS / "MANIFEST.json"
    manifest = {}
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    block = manifest.setdefault(model, {"active": version, "versions": {}})
    block.setdefault("versions", {})
    block["versions"][version] = {
        "file": f"{model}/{version}.pt",
        "sha256": digest,
        "bytes": pt_path.stat().st_size,
        "created": meta.get("created") or date.today().isoformat(),
        "git_commit": _git_commit(),
        "architecture": meta["architecture"],
        "preprocessing": meta["preprocessing"],
        "trained_on": meta.get("trained_on", ""),
        "metrics": meta.get("metrics", {}),
        "thresholds": meta.get("thresholds", {}),
        **{key: meta[key] for key in ("drive_path", "source_sha256", "evaluation_id", "code_sha256") if key in meta},
    }
    block["active"] = version
    temporary = manifest_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(manifest_path)
    print(f"registered {model} {version} as active")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", nargs=2, metavar=("MODEL", "VERSION"), required=True)
    args = parser.parse_args(argv)
    register(args.register[0], args.register[1])
    return 0


if __name__ == "__main__":
    sys.exit(main())
