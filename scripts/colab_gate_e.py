"""Compare the preserved detector epoch 3 and the archived bundle without training."""

from __future__ import annotations

import argparse
import json
import subprocess
import tarfile
import time
from pathlib import Path

import torch

from colab_stage_c import _rclone
from lungscope.config import get_config
from lungscope.data.detector_shards import extract_members, sha256_file
from lungscope.settings import get_settings
from lungscope.train.common import load_yaml

ROOT = "gdrive:lungscope"
OUTPUT = f"{ROOT}/runs/detector/epoch03-comparison-v1"
BUNDLE = "00b9ec6bb3710807d173efa7ec4fdf3eec20cde55e27f3d5dab267a08f1bfde7"
BASELINE = "b5e79231466adae93a6fe8e8594029e9add142914e223b879aa0343bb2402d01"
EPOCH_3 = "be74f60331d4858f2d70fc89c08a01e26144d609e30b70711393fd189cdec8f0"


def verified_download(remote: str, path: Path, digest: str) -> None:
    _rclone("copyto", remote, str(path), "--checksum", "--tpslimit", "2")
    if sha256_file(path) != digest:
        raise ValueError(f"SHA-256 mismatch for {path.name}")


def upload(path: Path) -> None:
    remote = f"{OUTPUT}/{path.name}"
    _rclone("copyto", str(path), remote, "--checksum", "--tpslimit", "2")


def publish(work: Path, name: str, record: dict) -> None:
    path = work / name
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    upload(path)
    info = json.loads(_rclone("lsjson", f"{OUTPUT}/{name}", "--stat", "--hash", "--hash-type", "SHA-256").stdout)
    if info["Hashes"]["sha256"] != sha256_file(path) or info["Size"] != path.stat().st_size:
        raise ValueError(f"published {name} did not match its Drive receipt")
    print(f"PUBLISHED {name} {info['Size']} {info['Hashes']['sha256']}", flush=True)


def restore_validation(work: Path, cache: Path, manifest: dict) -> None:
    """Download the named archives in one transfer and extract only validation members."""
    stage = work / "shards"
    stage.mkdir(exist_ok=True)
    filters = work / "shards.txt"
    filters.write_text("\n".join(manifest["shards"]) + "\n", encoding="utf-8")
    start = time.monotonic()
    subprocess.run([
        "rclone", "copy", f"{ROOT}/caches/detector/shards", str(stage),
        "--files-from-raw", str(filters), "--transfers", "4", "--tpslimit", "2",
        "--stats", "30s", "--stats-one-line", "--stats-log-level", "NOTICE", "--checksum", "--retries", "2",
    ], check=True, timeout=3600)
    elapsed = time.monotonic() - start
    for name, spec in manifest["shards"].items():
        path = stage / name
        if path.stat().st_size != spec["bytes"]:
            raise ValueError(f"wrong archive byte count: {name}")
        extract_members(path, cache, spec["members"], expected_sha256=spec["sha256"])
        path.unlink()
    print(f"VALIDATION_RESTORE {len(manifest['shards'])} shards in {elapsed:.1f}s download, "
          f"{time.monotonic() - start:.1f}s verified", flush=True)


def restore_compact(work: Path, cache: Path, manifest_sha: str, source_manifest_sha: str) -> str:
    remote = f"{ROOT}/caches/detector-validation-v1"
    stage = work / "compact"
    stage.mkdir(exist_ok=True)
    path = stage / "manifest.json"
    verified_download(f"{remote}/manifest.json", path, manifest_sha)
    receipt = json.loads(path.read_text(encoding="utf-8"))
    if receipt["source_manifest_sha256"] != source_manifest_sha:
        raise ValueError("compact archive was generated for a different source manifest")
    filters = stage / "files.txt"
    filters.write_text("\n".join(receipt["shards"]) + "\n", encoding="utf-8")
    started = time.monotonic()
    subprocess.run([
        "rclone", "copy", remote, str(stage), "--files-from-raw", str(filters), "--transfers", "4",
        "--checksum", "--tpslimit", "2", "--stats", "30s", "--stats-log-level", "NOTICE",
    ], check=True, timeout=900)
    cache.mkdir(parents=True, exist_ok=True)
    for name, spec in receipt["shards"].items():
        path = stage / name
        if path.stat().st_size != spec["size"] or sha256_file(path) != spec["sha256"]:
            raise ValueError(f"compact detector archive mismatch: {name}")
        with tarfile.open(path) as archive:
            archive.extractall(cache, filter="data")
        path.unlink()
    print(f"COMPACT_RESTORE seconds={time.monotonic() - started:.1f} bytes={receipt['tar_bytes']}", flush=True)
    return receipt["corpus_sha256"]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compact-manifest-sha")
    parser.add_argument("--resume-evaluator-sha")
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in the detector comparison job")
    settings = get_settings()
    work = settings.runs_dir / "epoch03-comparison-v1"
    work.mkdir(parents=True, exist_ok=True)
    if args.resume_evaluator_sha:
        import zipfile

        snapshot = work / "evaluation-source.zip"
        verified_download(f"{OUTPUT}/evaluation-source.zip", snapshot, args.resume_evaluator_sha)
        evaluator = settings.repo_root / "src/lungscope/train/detector.py"
        with zipfile.ZipFile(snapshot) as archive:
            evaluator.write_bytes(archive.read("src/lungscope/train/detector.py"))
    from lungscope.train.detector import evaluate_phantom, evaluate_split, validation_corpus

    cfg = load_yaml(settings.repo_root / "configs/detector.yaml")
    manifest_path = settings.repo_root / "configs/detector_validation.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if sha256_file(settings.splits_dir / "val.csv") != manifest["split_sha256"]:
        raise ValueError("detector validation split changed")

    archive = work / "bundles.tar.gz"
    verified_download(f"{ROOT}/rescue/bundles.tar.gz", archive, BUNDLE)
    with tarfile.open(archive) as tar:
        member = tar.getmember("bundles/lung_nodule_ct_detection/models/model.pt")
        tar.extract(member, work, filter="data")
    baseline = work / member.name
    if sha256_file(baseline) != BASELINE:
        raise ValueError("downloaded detector bundle weights changed")
    epoch_3 = work / "epoch03-last.pt"
    verified_download(f"{ROOT}/runs/detector/gate-e/last.pt", epoch_3, EPOCH_3)
    candidates = {"epoch03": epoch_3, "baseline": baseline}
    if args.resume_evaluator_sha:
        phantom_path = work / "phantom.json"
        verified_download(
            f"{OUTPUT}/phantom.json", phantom_path,
            "a0356b9a0f6169d67cd2856b688f19d28d1d659012fd37d7d9f7f9e08e77c5d6",
        )
        phantom = json.loads(phantom_path.read_text(encoding="utf-8"))
        if any(phantom[name]["weights_sha256"] != sha256_file(path) for name, path in candidates.items()):
            raise ValueError("preserved phantom report was generated by different weights")
    else:
        phantom_dir = work / "phantom"
        subprocess.run([str(Path("/content/venv/bin/python")), "scripts/make_phantom.py", "--out", str(phantom_dir)], check=True)
        phantom = {}
        for name, weights in candidates.items():
            report = evaluate_phantom(cfg, phantom_dir, weights)
            report["weights_sha256"] = sha256_file(weights)
            phantom[name] = report
        publish(work, "phantom.json", phantom)
        print("PHANTOM_COMPARISON " + json.dumps(phantom), flush=True)

    cache = get_config().cache_dir("detector")
    restored_digest = None
    if args.compact_manifest_sha:
        restored_digest = restore_compact(work, cache, args.compact_manifest_sha, sha256_file(manifest_path))
    else:
        restore_validation(work, cache, manifest)
    corpus = validation_corpus(cache)
    if len(corpus[0]) != manifest["n_available_series"]:
        raise ValueError(f"detector validation count changed: {len(corpus[0])}")
    if restored_digest is not None and corpus[1] != restored_digest:
        raise ValueError("restored validation corpus digest differs from compact cache receipt")
    existing = set(_rclone("lsf", OUTPUT, "--files-only").stdout.splitlines())

    def restore_predictions(path: Path) -> None:
        if path.name in existing:
            _rclone("copyto", f"{OUTPUT}/{path.name}", str(path), "--checksum")

    scores = {}
    for name, weights in candidates.items():
        result = evaluate_split(
            cache, cfg, weights, corpus=corpus, prediction_dir=work,
            on_checkpoint=upload, restore_predictions=restore_predictions,
        )
        if result["n_truths"] != 212:
            raise ValueError(f"detector validation truth count changed: {result['n_truths']}")
        scores[name] = result
        publish(work, f"{name}-froc.json", result)
    winner = max(("baseline", "epoch03"), key=lambda name: scores[name]["sensitivity_at_1_fp"])
    summary = {
        "winner_by_validation": winner, "selected_sensitivity_at_1_fp": scores[winner]["sensitivity_at_1_fp"],
        "passes_froc_floor": scores[winner]["sensitivity_at_1_fp"] >= 0.80,
        "passes_phantom": phantom[winner]["passed"],
        "evaluation_ids": {name: score["evaluation_id"] for name, score in scores.items()},
        "runs_training": False,
    }
    publish(work, "summary.json", summary)
    print("GATE_E_COMPARISON " + json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
