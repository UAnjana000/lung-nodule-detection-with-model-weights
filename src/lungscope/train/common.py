"""Checkpoint helpers shared by the three trainers."""

from __future__ import annotations

from pathlib import Path

import torch
import yaml


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def run_dir(model_name: str) -> Path:
    from lungscope.settings import get_settings

    path = get_settings().runs_dir / model_name
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_checkpoint(path: Path, model, optimizer, step: int, metrics: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict() if optimizer is not None else None,
            "step": int(step),
            "metrics": metrics,
        },
        path,
    )


def write_metrics(directory: Path, metrics: dict) -> Path:
    """The epoch record that is synced next to ``last.pt`` and ``best.pt``."""
    import json

    path = directory / "metrics.json"
    path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return path


def _rclone_copyto(src: Path, remote: str) -> None:
    """One file, ``--tpslimit 2``. A 403 waits 60s, up to 30 attempts."""
    import os
    import subprocess
    import time

    config = os.environ.get("RCLONE_CONFIG", "/root/.config/rclone/rclone.conf")
    if not Path(config).is_file():
        return
    for attempt in range(1, 31):
        proc = subprocess.run(
            [
                "rclone",
                "copyto",
                str(src),
                remote,
                "--config",
                config,
                "--drive-chunk-size",
                "128M",
                "--tpslimit",
                "2",
                "--retries",
                "1",
                "--low-level-retries",
                "1",
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            return
        detail = (proc.stderr or proc.stdout or "").strip().splitlines()
        line = detail[-1][:200] if detail else f"exit {proc.returncode}"
        rate_limited = "403" in (proc.stderr or "") or "rateLimit" in (proc.stderr or "")
        wait = 60 if rate_limited else min(180, 20 * attempt)
        print(f"    checkpoint {src.name} attempt {attempt}/30 failed; sleeping {wait}s; {line}", flush=True)
        time.sleep(wait)
    raise RuntimeError(f"gave up syncing {src.name} to {remote}")


def sync_epoch(model_name: str, run_name: str, directory: Path) -> None:
    """Copy ``last.pt``, ``best.pt`` and ``metrics.json`` to Drive, one file at a time."""
    remote_dir = f"gdrive:lungscope/runs/{model_name}/{run_name}"
    for name in ("last.pt", "best.pt", "metrics.json"):
        src = directory / name
        if src.is_file():
            _rclone_copyto(src, f"{remote_dir}/{name}")


def restore_run(model_name: str, run_name: str, directory: Path) -> bool:
    """Pull a previous epoch's checkpoints when ``--resume`` starts on a fresh disk."""
    import os
    import subprocess

    config = os.environ.get("RCLONE_CONFIG", "/root/.config/rclone/rclone.conf")
    if not Path(config).is_file():
        return False
    directory.mkdir(parents=True, exist_ok=True)
    remote_dir = f"gdrive:lungscope/runs/{model_name}/{run_name}"
    found = False
    for name in ("last.pt", "best.pt", "metrics.json"):
        dest = directory / name
        proc = subprocess.run(
            [
                "rclone",
                "copyto",
                f"{remote_dir}/{name}",
                str(dest),
                "--config",
                config,
                "--drive-chunk-size",
                "128M",
                "--tpslimit",
                "2",
                "--retries",
                "1",
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0 and dest.is_file():
            found = True
    return found


class CheckpointRejected(RuntimeError):
    """The checkpoint does not match this model, or its recorded metrics are not finite."""

    def __init__(self, report: dict):
        self.report = report
        reason = report.get("reason")
        detail = (
            f"{len(report.get('missing', []))} missing, "
            f"{len(report.get('unexpected', []))} unexpected, "
            f"{len(report.get('mismatched', []))} shape mismatches"
        )
        super().__init__(f"checkpoint rejected: {detail}" + (f"; {reason}" if reason else ""))


def assess_state_dict(model, state: dict) -> dict:
    """Name and shape comparison. This does not load weights and does not ignore mismatches."""
    own = model.state_dict()
    missing = sorted(key for key in own if key not in state)
    unexpected = sorted(
        key for key, value in state.items() if torch.is_tensor(value) and key not in own
    )
    mismatched = []
    matched = 0
    for key, value in own.items():
        if key not in state:
            continue
        other = state[key]
        if not torch.is_tensor(other) or tuple(other.shape) != tuple(value.shape):
            mismatched.append(
                {
                    "key": key,
                    "checkpoint": list(other.shape) if torch.is_tensor(other) else None,
                    "model": list(value.shape),
                }
            )
        else:
            matched += 1
    return {
        "missing": missing,
        "unexpected": unexpected,
        "mismatched": mismatched,
        "n_model": len(own),
        "n_matched": matched,
        "compatible": not missing and not unexpected and not mismatched,
    }


def load_checkpoint(path: Path, model, optimizer=None) -> dict:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    state = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    model.load_state_dict(state)
    if optimizer is not None and isinstance(blob, dict) and blob.get("optimizer"):
        optimizer.load_state_dict(blob["optimizer"])
    return blob if isinstance(blob, dict) else {}


def load_verified_checkpoint(path: Path, model, optimizer=None) -> dict:
    """Load only when every parameter name and shape matches and recorded losses are finite.

    A missing key, an unexpected parameter, a shape mismatch, or a non-finite metric
    raises ``CheckpointRejected``. Nothing is loaded with ``strict=False``.
    """
    import math

    blob = torch.load(path, map_location="cpu", weights_only=False)
    state = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    if not isinstance(state, dict):
        raise CheckpointRejected(
            {"missing": [], "unexpected": [], "mismatched": [], "reason": "state is not a dict"}
        )
    report = assess_state_dict(model, state)
    metrics = blob.get("metrics") if isinstance(blob, dict) else None
    if isinstance(metrics, dict):
        for key, value in metrics.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool) and not math.isfinite(float(value)):
                report = dict(report)
                report["compatible"] = False
                report["reason"] = f"non-finite metric {key}"
                break
    if not report["compatible"]:
        raise CheckpointRejected(report)
    model.load_state_dict(state, strict=True)
    if optimizer is not None and isinstance(blob, dict) and blob.get("optimizer"):
        optimizer.load_state_dict(blob["optimizer"])
    return blob if isinstance(blob, dict) else {"state_dict": state}
