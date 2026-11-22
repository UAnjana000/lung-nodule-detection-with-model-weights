"""Measure the two real-input CUDA paths, including checkpoint transfer and restore."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from colab_stage_c import _rclone
from lungscope.data.detector_shards import sha256_file
from lungscope.eval.cls_metrics import evaluate_classifier
from lungscope.eval.seg_metrics import evaluate_segmenter
from lungscope.models.classifier import build_classifier
from lungscope.models.segmenter import build_segmenter
from lungscope.settings import get_settings
from lungscope.train.common import load_yaml
from lungscope.train.nodule_data import classifier_input, load_nodule_record, nodule_records
from profile_training import nodule_training

REMOTE = "gdrive:lungscope/runs/nodule-pilot/l4-v1"


def timed(fn, *args, **kwargs):
    start = time.perf_counter()
    value = fn(*args, **kwargs)
    return value, time.perf_counter() - start


def verify_drive(local: Path, name: str):
    remote = f"{REMOTE}/{name}"
    _, upload_s = timed(_rclone, "copyto", str(local), remote, "--checksum", "--tpslimit", "2")
    remote_info = json.loads(_rclone("lsjson", remote, "--stat", "--hash", "--hash-type", "SHA-256").stdout)
    digest = sha256_file(local)
    if remote_info["Size"] != local.stat().st_size or remote_info["Hashes"]["sha256"] != digest:
        raise RuntimeError(f"checkpoint did not persist on Drive: {name}")
    return remote, digest, upload_s


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("L4 profiling requested but CUDA is unavailable")
    torch.set_num_threads(2)
    work = get_settings().runs_dir / "nodule-pilot-l4-v1"
    work.mkdir(parents=True, exist_ok=True)
    rows = nodule_records("val")
    sample = [rows[i] for i in range(0, len(rows), len(rows) // 16)][:16]
    results = {}
    for task in ("segmenter", "classifier"):
        config = load_yaml(Path(f"configs/{task}.yaml"))
        local = work / f"{task}-probe.pt"
        device = torch.device("cuda")
        summary, elapsed = timed(nodule_training, task, config, device=device, count=12, checkpoint=local)
        summary["workload_seconds"] = elapsed
        remote, digest, upload = verify_drive(local, local.name)
        downloaded = work / f"{task}-restored.pt"
        _, restore = timed(_rclone, "copyto", remote, str(downloaded), "--checksum", "--tpslimit", "2")
        if sha256_file(downloaded) != digest:
            raise RuntimeError(f"restored probe digest mismatch: {task}")
        summary.update(remote_checkpoint=remote, drive_upload_s=upload, drive_restore_s=restore)
        state = torch.load(downloaded, map_location="cpu", weights_only=True)
        if task == "segmenter":
            model = build_segmenter(config["arch_args"]).to(device)
            model.load_state_dict(state["state_dict"], strict=True)
            _, val_s = timed(evaluate_segmenter, model, "val", dice_only=True,
                             cases=(load_nodule_record(row) for row in sample))
        else:
            model = build_classifier(config["arch_args"]).to(device)
            model.load_state_dict(state["state_dict"], strict=True)
            _, val_s = timed(evaluate_classifier, model, "val", batches=(
                {**row, "image": classifier_input(load_nodule_record(row)["image"], config["windows"])}
                for row in sample
            ))
        del model, state
        summary["validation_probe_seconds"] = val_s
        summary["validation_probe_cases"] = len(sample)
        results[task] = summary
        path = work / f"{task}-profile.json"
        path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        verify_drive(path, path.name)
        print(f"GPU_PROFILE {task} elapsed_s={elapsed:.2f} applied={summary['updates']} "
              f"peak_bytes={summary['peak_allocated_bytes']} validation_s={val_s:.2f}", flush=True)
    print("GPU_PROFILE_DONE " + json.dumps({task: result["checkpoint_sha256"] for task, result in results.items()}),
          flush=True)


if __name__ == "__main__":
    main()
