"""Restore only archived nodule training inputs required by the requested experiments."""

from __future__ import annotations

import argparse
import json
import subprocess
import tarfile
import time
from pathlib import Path

from lungscope.data.detector_shards import sha256_file
from lungscope.settings import get_settings

RESCUE_SHA = "13f3326841158161da0c07e2e1af1d25208fe104247752f0e4cd2a25a416314d"


def restore_group(name: str, spec: dict, output: Path, workspace: Path) -> None:
    receipt = output / ".archive-receipt.json"
    if receipt.is_file() and json.loads(receipt.read_text(encoding="utf-8")) == spec:
        print(f"RESTORE_REUSED {name}", flush=True)
        return
    archives = workspace / name
    archives.mkdir(parents=True, exist_ok=True)
    filters = archives / "archives.txt"
    filters.write_text("\n".join(spec["shards"]) + "\n", encoding="utf-8")
    started = time.perf_counter()
    subprocess.run([
        "rclone", "copy", spec["drive"], str(archives), "--files-from-raw", str(filters),
        "--transfers", "4", "--tpslimit", "2", "--checksum", "--retries", "2",
        "--stats", "30s", "--stats-log-level", "NOTICE",
    ], check=True, timeout=1800)
    downloaded = time.perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    for filename, expected in spec["shards"].items():
        path = archives / filename
        if path.stat().st_size != expected["bytes"] or sha256_file(path) != expected["sha256"]:
            raise ValueError(f"{name} archive checksum mismatch: {path.name}")
        with tarfile.open(path) as archive:
            archive.extractall(output, filter="data")
        path.unlink()
    receipt.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    print(f"TRAINING_INPUTS {name} shards={len(spec['shards'])} download_s={downloaded-started:.1f} "
          f"verified_restore_s={time.perf_counter()-started:.1f}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args(argv)
    from lungscope.augment.offline import read_index
    from lungscope.train.nodule_data import nodule_records

    settings = get_settings()
    work = settings.runs_dir / "training-inputs"
    work.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((settings.repo_root / "configs/nodule_cache_manifest.json").read_text(encoding="utf-8"))
    rescue = Path("/tmp/jl_derived_rescue.tar")
    if not rescue.is_file() or sha256_file(rescue) != RESCUE_SHA:
        raise ValueError("bootstrap did not leave the verified nodule table archive")
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(rescue) as archive:
        with archive.extractfile("data/nodules.parquet") as source:
            (settings.data_dir / "nodules.parquet").write_bytes(source.read())
    restore_group("nodules", manifest["nodules"], settings.processed_dir / "nodules", work)
    if args.offline:
        restore_group("augmented", manifest["augmented"], settings.data_dir / "augmented" / "mix", work)
    train = nodule_records("train", offline=args.offline)
    validation = nodule_records("val")
    originals = sum(not record["offline"] for record in train)
    if originals != 1976 or len(validation) != 412 or (args.offline and len(read_index("mix")) != 7904):
        raise ValueError("restored nodule archive counts differ from the frozen input recipe")
    if {row["patient"] for row in train} & {row["patient"] for row in validation}:
        raise ValueError("patients occur in both training and validation")
    print(f"NODULE_INPUTS_READY train={len(train)} validation={len(validation)} offline={args.offline}", flush=True)


if __name__ == "__main__":
    main()
