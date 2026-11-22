"""Publish a compact, verified cache of just the fixed detector validation scans."""

from __future__ import annotations

import json
import subprocess
import tarfile
import time
from pathlib import Path

from colab_gate_e import ROOT, restore_validation
from colab_stage_c import _rclone
from lungscope.data.detector_shards import sha256_file
from lungscope.settings import get_settings
from lungscope.train.detector import validation_corpus

REMOTE = f"{ROOT}/caches/detector-validation-v1"
EXPECTED_CORPUS = "0fec44d6a832c1635a41f4194b5ce6d238bada62b1544ee96ac85e199f64173b"


def main() -> int:
    settings = get_settings()
    work = settings.runs_dir / "detector-validation-v1"
    work.mkdir(parents=True, exist_ok=True)
    source = settings.repo_root / "configs/detector_validation.json"
    manifest = json.loads(source.read_text(encoding="utf-8"))
    if sha256_file(settings.splits_dir / "val.csv") != manifest["split_sha256"]:
        raise ValueError("detector validation split changed")
    source_digest = sha256_file(source)
    existing = _rclone("lsf", REMOTE, "--files-only", check=False)
    if "manifest.json" in existing.stdout.splitlines():
        raise ValueError("a complete validation cache already exists; verify it before rebuilding")
    cache = work / "volumes"
    restore_validation(work, cache, manifest)
    rows, digest = validation_corpus(cache)
    if digest != EXPECTED_CORPUS or len(rows) != manifest["n_available_series"]:
        raise ValueError("compact staging corpus differs from the original verified evaluation")
    shards = {}
    for offset in range(0, len(rows), 12):
        selected = rows[offset:offset + 12]
        name = f"val-{offset // 12:02d}.tar"
        path = work / name
        with tarfile.open(path, "w") as archive:
            for image, meta in selected:
                annotation = cache / f"{meta['series_uid']}.boxes.json"
                archive.add(image, arcname=image.name)
                archive.add(annotation, arcname=annotation.name)
        shards[name] = {"size": path.stat().st_size, "sha256": sha256_file(path)}
    started = time.monotonic()
    subprocess.run([
        "rclone", "copy", str(work), REMOTE, "--include", "val-*.tar", "--transfers", "4",
        "--checksum", "--tpslimit", "2", "--stats", "30s", "--stats-log-level", "NOTICE",
    ], check=True, timeout=1500)
    objects = json.loads(_rclone("lsjson", REMOTE, "--files-only", "--hash", "--hash-type", "SHA-256").stdout)
    observed = {
        obj["Name"]: {"size": obj["Size"], "sha256": obj["Hashes"]["sha256"]}
        for obj in objects if obj["Name"].startswith("val-")
    }
    if observed != shards:
        raise ValueError("Drive verification failed for compact validation shards")
    receipt = {
        "corpus_sha256": digest, "source_manifest_sha256": source_digest, "shards": shards,
        "n_scans": len(rows), "tar_bytes": sum(record["size"] for record in shards.values()),
    }
    target = work / "manifest.json"
    target.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    _rclone("copyto", str(target), f"{REMOTE}/manifest.json", "--checksum", "--immutable")
    remote_manifest = json.loads(_rclone("lsjson", f"{REMOTE}/manifest.json", "--stat", "--hash",
                                        "--hash-type", "SHA-256").stdout)
    if remote_manifest["Hashes"]["sha256"] != sha256_file(target):
        raise ValueError("Drive validation cache receipt hash differs")
    print(f"COMPACT_CACHE_OK scans={len(rows)} archive_bytes={receipt['tar_bytes']} "
          f"upload_seconds={time.monotonic() - started:.1f} sha256={sha256_file(target)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
