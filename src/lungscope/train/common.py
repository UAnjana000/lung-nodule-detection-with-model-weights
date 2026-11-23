"""Checkpoint helpers shared by the three trainers."""

from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import yaml


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def run_dir(model_name: str) -> Path:
    from lungscope.settings import get_settings

    path = get_settings().runs_dir / model_name
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_checkpoint(path: Path, model, optimizer, step: int, metrics: dict, **state) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(
        {
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict() if optimizer is not None else None,
            "step": int(step),
            "metrics": metrics,
            **state,
        },
        temporary,
    )
    temporary.replace(path)


def seed_training(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def training_device(cfg: dict) -> torch.device:
    value = cfg.get("device", "auto")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if value == "auto" else torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA training was requested but CUDA is unavailable")
    return device


def initialize_model(model, config: dict, checkpoint: Path | None, *, resume: bool) -> None:
    """Strictly load a declared weight-only source for a distinct training run."""
    if resume:
        if checkpoint is not None:
            raise ValueError("a resume restores the run's own checkpoint")
        return
    expected = config.get("initial_checkpoint_sha256")
    if checkpoint is None and expected is None:
        return
    from lungscope.data.detector_shards import sha256_file

    if checkpoint is None or sha256_file(checkpoint) != expected:
        raise ValueError("initialization checkpoint does not match the configured SHA-256")
    source = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(source["state_dict"], strict=True)


def digest_object(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def backward_training_loss(loss, optimizer, scaler, *, reset=True, divisor=1) -> float:
    """Add one normalized loss to the active optimizer gradient group."""
    if not bool(torch.isfinite(loss)):
        raise RuntimeError("non-finite training loss")
    if reset:
        optimizer.zero_grad(set_to_none=True)
    scaler.scale(loss if divisor == 1 else loss / divisor).backward()
    return float(loss.detach())


def apply_optimizer_step(optimizer, scaler, *, inspect=False) -> bool:
    """Apply the optimizer once and report whether AMP skipped the step."""
    probe = None
    if inspect:
        for group in optimizer.param_groups:
            for parameter in reversed(group["params"]):
                if parameter.grad is not None and bool(parameter.grad.ne(0).any()):
                    probe = (parameter, parameter.detach().clone())
                    break
            if probe is not None:
                break
    scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    applied = scaler.get_scale() >= scale
    if inspect and applied and (probe is None or torch.equal(probe[0].detach(), probe[1])):
        raise RuntimeError("training backward pass did not change the inspected parameter")
    return applied


def update_parameters(loss, optimizer, scaler, *, inspect=False) -> tuple[float, bool]:
    value = backward_training_loss(loss, optimizer, scaler)
    return value, apply_optimizer_step(optimizer, scaler, inspect=inspect)


class EpochRun:
    """Resume exact epoch-boundary state and checkpoint by a declared validation score."""

    def __init__(
        self, task, cfg, model, optimizer, data_identity, *, scheduler=None,
        scaler=None, resume=False, initial_best=None,
    ):
        from lungscope.data.detector_shards import sha256_file
        from lungscope.settings import get_settings

        self.task = task
        self.name = str(cfg.get("run_name", task))
        self.directory = run_dir(self.name)
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.scaler = scaler
        self.device = next(model.parameters()).device
        self.step = 0
        self.epoch = 0
        self.best = initial_best
        self.best_epoch = 0
        self.metrics = {}
        splits = get_settings().splits_dir
        self.identity = digest_object({
            "format": 2, "task": task, "config": cfg, "data": data_identity,
            "splits": {name: sha256_file(splits / f"{name}.csv") for name in ("train", "val")},
            "device": self.device.type, "torch": str(torch.__version__),
        })
        self.updates_per_epoch = int(cfg.get("updates_per_epoch", 0))
        last = self.directory / "last.pt"
        if not resume:
            if last.exists():
                raise RuntimeError(f"run {self.name} already exists; use --resume or a distinct name")
            return
        if not last.is_file():
            restore_run(task, self.name, self.directory)
        if not last.is_file():
            raise FileNotFoundError(f"no durable last.pt for run {self.name}")
        blob = torch.load(last, map_location="cpu", weights_only=False)
        if blob.get("identity") != self.identity:
            raise RuntimeError(f"checkpoint lineage mismatch for run {self.name}")
        self.metrics = blob["metrics"]
        self.epoch = self.metrics["epoch"]
        self.step = blob["step"]
        if not (
            type(self.epoch) is int and 1 <= self.epoch <= int(cfg["epochs"])
            and type(self.step) is int and self.step > 0
            and self.metrics["step"] == self.step
            and blob["optimizer"]["state"]
            and math.isfinite(self.metrics["loss"])
        ):
            raise RuntimeError(f"invalid checkpoint counters or optimizer state for {self.name}")
        if self.updates_per_epoch and self.step > self.epoch * self.updates_per_epoch:
            raise RuntimeError(f"checkpoint exceeds the run update budget for {self.name}")
        tensors = list(blob["state_dict"].values())
        tensors.extend(value for group in blob["optimizer"]["state"].values() for value in group.values()
                       if torch.is_tensor(value))
        if not all(bool(torch.isfinite(value).all()) for value in tensors):
            raise RuntimeError(f"non-finite checkpoint tensors for {self.name}")
        model.load_state_dict(blob["state_dict"], strict=True)
        optimizer.load_state_dict(blob["optimizer"])
        for parameter, slots in optimizer.state.items():
            for name in ("momentum_buffer", "exp_avg", "exp_avg_sq"):
                if name in slots and slots[name].shape != parameter.shape:
                    raise RuntimeError(f"invalid optimizer slot {name} for {self.name}")
        if scheduler is not None:
            scheduler.load_state_dict(blob["scheduler"])
        if scaler is not None:
            scaler.load_state_dict(blob["scaler"])
        self.best = blob["best"]
        self.best_epoch = blob["best_epoch"]
        rng = blob["rng"]
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.random.set_rng_state(rng["torch"])
        if self.device.type == "cuda":
            torch.cuda.set_rng_state_all(rng["cuda"])

    def finish_epoch(self, epoch, metrics, selection=None):
        if self.scheduler is not None:
            self.scheduler.step()
        if selection is not None:
            if not all(math.isfinite(value) for value in selection):
                raise RuntimeError(f"non-finite selection score for {self.name}")
            if self.best is None or selection > self.best:
                self.best = selection
                self.best_epoch = epoch
                save_checkpoint(
                    self.directory / "best.pt", self.model, None, self.step,
                    {**metrics, "epoch": epoch, "step": self.step}, identity=self.identity,
                )
        self.epoch = epoch
        self.metrics = {
            **metrics, "epoch": epoch, "step": self.step, "best_epoch": self.best_epoch,
            "learning_rate_next": self.optimizer.param_groups[0]["lr"],
        }
        save_checkpoint(
            self.directory / "last.pt", self.model, self.optimizer, self.step, self.metrics,
            identity=self.identity, best=self.best, best_epoch=self.best_epoch,
            scheduler=self.scheduler.state_dict() if self.scheduler is not None else None,
            scaler=self.scaler.state_dict() if self.scaler is not None else None,
            rng={
                "python": random.getstate(), "numpy": np.random.get_state(),
                "torch": torch.random.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if self.device.type == "cuda" else None,
            },
        )
        write_metrics(self.directory, self.metrics)
        sync_epoch(self.task, self.name, self.directory)
        print("EPOCH_DONE " + json.dumps(self.metrics, sort_keys=True), flush=True)


def write_metrics(directory: Path, metrics: dict) -> Path:
    """The epoch record that is synced next to ``last.pt`` and ``best.pt``."""
    import json

    path = directory / "metrics.json"
    path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return path


def _rclone_copyto(src: Path, remote: str) -> None:
    """Upload one file with Drive checksum comparison and one bounded transient retry."""
    import os
    import subprocess
    import time

    config = os.environ.get("RCLONE_CONFIG", "/root/.config/rclone/rclone.conf")
    if not Path(config).is_file():
        return
    assumed_bytes_per_second = 2 * 1024 * 1024
    transfer_seconds = (src.stat().st_size + assumed_bytes_per_second - 1) // assumed_bytes_per_second
    timeout = min(900, max(120, 90 + transfer_seconds))
    for attempt in range(1, 3):
        try:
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
                    "--checksum",
                    "--tpslimit",
                    "2",
                    "--retries",
                    "1",
                    "--low-level-retries",
                    "1",
                ],
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            if attempt == 2:
                raise RuntimeError(f"gave up syncing {src.name} to {remote}") from exc
            print(f"checkpoint {src.name} exceeded {timeout}s; retry in 5s", flush=True)
            time.sleep(5)
            continue
        if proc.returncode == 0:
            return
        detail = (proc.stderr or proc.stdout or "").strip().splitlines()
        line = detail[-1][:200] if detail else f"exit {proc.returncode}"
        rate_limited = "403" in (proc.stderr or "") or "rateLimit" in (proc.stderr or "")
        if attempt == 1 and (rate_limited or any(word in line.lower() for word in ("timeout", "connection", "503"))):
            wait = 60 if rate_limited else 5
            print(f"checkpoint {src.name} transient failure; retry in {wait}s; {line}", flush=True)
            time.sleep(wait)
            continue
        break
    raise RuntimeError(f"gave up syncing {src.name} to {remote}")


def sync_epoch(model_name: str, run_name: str, directory: Path) -> None:
    """Commit a checksum-verified epoch on Drive before advancing the resume pointer."""
    import os
    import subprocess

    from lungscope.data.detector_shards import sha256_file

    config = Path(os.environ.get("RCLONE_CONFIG", "/root/.config/rclone/rclone.conf"))
    if not config.is_file():
        return
    remote_dir = f"gdrive:lungscope/runs/{model_name}/{run_name}"
    metrics_file = directory / "metrics.json"
    epoch = int(json.loads(metrics_file.read_text(encoding="utf-8"))["epoch"])
    receipt = {"version": 1, "epoch": epoch, "files": {}}
    for name in ("last.pt", "best.pt", "metrics.json"):
        src = directory / name
        if not src.is_file():
            continue
        digest = sha256_file(src)
        relative = f"weights/best-{digest}.pt" if name == "best.pt" else f"epochs/{epoch:04d}/{name}"
        remote = f"{remote_dir}/{relative}"
        _rclone_copyto(src, remote)
        info = subprocess.run(
            ["rclone", "lsjson", remote, "--stat", "--hash", "--hash-type", "SHA-256",
             "--config", str(config), "--retries", "1"],
            check=True, capture_output=True, text=True, timeout=35,
        )
        observed = json.loads(info.stdout)
        size = src.stat().st_size
        if observed["Size"] != size or observed["Hashes"]["sha256"] != digest:
            raise RuntimeError(f"Drive checkpoint digest mismatch for {name}")
        receipt["files"][name] = {"path": relative, "sha256": digest, "bytes": size}
    pointer = directory / "checkpoint.json"
    temporary = pointer.with_suffix(".tmp")
    temporary.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    temporary.replace(pointer)
    _rclone_copyto(pointer, f"{remote_dir}/checkpoint.json")
    print(f"CHECKPOINT_DURABLE {remote_dir}/checkpoint.json epoch={epoch}", flush=True)


def restore_run(model_name: str, run_name: str, directory: Path) -> bool:
    """Restore only the generation named by the last verified Drive receipt."""
    import os
    import subprocess

    from lungscope.data.detector_shards import sha256_file

    config = os.environ.get("RCLONE_CONFIG", "/root/.config/rclone/rclone.conf")
    if not Path(config).is_file():
        return False
    directory.mkdir(parents=True, exist_ok=True)
    remote_dir = f"gdrive:lungscope/runs/{model_name}/{run_name}"
    receipt = directory / "checkpoint.json"

    def pull(relative, dest):
        subprocess.run(
            [
                "rclone",
                "copyto",
                f"{remote_dir}/{relative}",
                str(dest),
                "--config",
                config,
                "--drive-chunk-size",
                "128M",
                "--tpslimit",
                "2",
                "--checksum",
                "--retries",
                "1",
            ],
            check=True, capture_output=True, text=True, timeout=180,
        )

    pull("checkpoint.json", receipt)
    record = json.loads(receipt.read_text(encoding="utf-8"))
    if record.get("version") != 1 or type(record.get("epoch")) is not int:
        raise RuntimeError("unexpected remote checkpoint receipt format")
    for name in ("best.pt", "metrics.json", "last.pt"):
        spec = record["files"].get(name)
        if spec is None and name == "best.pt":
            continue
        expected = f"weights/best-{spec['sha256']}.pt" if name == "best.pt" else f"epochs/{record['epoch']:04d}/{name}"
        if spec["path"] != expected:
            raise RuntimeError("remote checkpoint receipt names a different generation")
        temp = directory / f"{name}.download"
        pull(expected, temp)
        if temp.stat().st_size != spec["bytes"] or sha256_file(temp) != spec["sha256"]:
            raise RuntimeError(f"downloaded checkpoint does not match the receipt: {name}")
        temp.replace(directory / name)
    return True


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
