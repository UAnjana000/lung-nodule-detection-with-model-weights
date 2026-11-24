"""Build binary-equivalent reader-vote targets for one frozen original-crop interval."""

from __future__ import annotations

import json
import shutil
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from audit_segmenter_reader_votes import reconstruct_votes
from colab_gate_e import ROOT, verified_download
from colab_stage_c import _rclone
from colab_training_inputs import RESCUE_SHA

from lungscope.data.detector_shards import sha256_file
from lungscope.data.lidc import default_database, load_annotations
from lungscope.preprocess.pipeline import nodule_cache_path
from lungscope.settings import get_settings
from lungscope.train.nodule_data import nodule_records
from lungscope.train.reader_votes import load_vote_archive


OUTPUT = f"{ROOT}/runs/segmenter/reader-vote-native-107-v1/targets"
DATABASE_SHA = "995989985bb17106808c40572ccac2ce0b6434b91283d4f773cdb967d47443cb"
TABLE_SHA = "f2872e363f58446a1f6751b292709f4ba3728137bc0d12938616ab9fdbb57ba9"
SEED, EPOCH, UPDATES = 107, 1, 768


def publish(path):
    remote = f"{OUTPUT}/{path.name}"
    _rclone("copyto", str(path), remote, "--immutable", "--checksum", "--tpslimit", "2")
    receipt = json.loads(_rclone("lsjson", remote, "--stat", "--hash", "--hash-type", "SHA-256").stdout)
    digest = sha256_file(path)
    if receipt["Hashes"]["sha256"] != digest or receipt["Size"] != path.stat().st_size:
        raise ValueError(f"published target checkpoint differs for {path.name}")
    print(f"READER_VOTE_TARGETS_PUBLISHED {path.name} {digest} {receipt['Size']}", flush=True)
    return digest


def write_targets(path, records, identity, measurements):
    lengths = [len(row[1]) for row in records.values()]
    np.savez_compressed(path, nodule_uids=np.asarray(list(records)),
                        reader_counts=np.asarray([row[0] for row in records.values()], dtype=np.uint8),
                        offsets=np.asarray([0, *np.cumsum(lengths)], dtype=np.int64),
                        indices=np.concatenate([row[1] for row in records.values()]).astype(np.int32),
                        votes=np.concatenate([row[2] for row in records.values()]).astype(np.uint8),
                        identity=np.asarray(json.dumps(identity, sort_keys=True)),
                        measurements=np.asarray(json.dumps(measurements, allow_nan=False)))


def main():
    started = time.monotonic()
    settings = get_settings()
    work = settings.runs_dir / "reader-vote-targets-v1"
    work.mkdir(parents=True, exist_ok=True)
    table = settings.data_dir / "nodules.parquet"
    rescue = Path("/tmp/jl_derived_rescue.tar")
    database = default_database()
    if (sha256_file(table), sha256_file(rescue), sha256_file(database)) != (TABLE_SHA, RESCUE_SHA, DATABASE_SHA):
        raise ValueError("the training table, native mask archive, or annotation database changed")
    train = nodule_records("train")
    validation = nodule_records("val")
    if len(train) != 1976 or len(validation) != 412 or {r["patient"] for r in train} & {r["patient"] for r in validation}:
        raise ValueError("the frozen training and validation inventory changed")
    schedule = np.random.default_rng([SEED, EPOCH]).permutation(len(train))[:UPDATES]
    ids = [train[i]["uid"] for i in schedule]
    table_rows = pd.read_parquet(table, columns=["nodule_uid", "scan_id", "patient_id", "series_uid", "n_readers"])
    table_rows = table_rows[table_rows.nodule_uid.isin(ids)].set_index("nodule_uid", verify_integrity=True)
    rows = [dict(table_rows.loc[uid], nodule_uid=uid) for uid in ids]
    if any(row["patient_id"] != train[i]["patient"] for i, row in zip(schedule, rows, strict=True)):
        raise ValueError("the scheduled reader-vote patients differ from the frozen train inventory")
    scans, annotations = load_annotations(database, scan_ids=tuple(int(row["scan_id"]) for row in rows if row["n_readers"] > 1))
    script_root = Path(__file__).resolve().parent
    identity = {"seed": SEED, "epoch": EPOCH, "attempts": UPDATES, "train_split_sha256": sha256_file(settings.splits_dir / "train.csv"),
                "table_sha256": TABLE_SHA, "rescue_sha256": RESCUE_SHA, "database_sha256": DATABASE_SHA,
                "cache_manifest_sha256": sha256_file(settings.repo_root / "configs/nodule_cache_manifest.json"),
                "preparation_sha256": sha256_file(Path(__file__)),
                "reconstruction_sha256": sha256_file(script_root / "audit_segmenter_reader_votes.py")}
    existing = set(_rclone("lsf", OUTPUT, "--files-only", check=False).stdout.splitlines())
    completed, all_measurements, part_digests = {}, [], {}
    native = work / "native-mask.npz"
    with tarfile.open(rescue) as archive:
        for start in range(0, len(rows), 64):
            block = rows[start:start + 64]
            path = work / f"targets-{start:04d}.npz"
            if path.name in existing:
                remote = f"{OUTPUT}/{path.name}"
                receipt = json.loads(_rclone("lsjson", remote, "--stat", "--hash", "--hash-type", "SHA-256").stdout)
                part_digests[path.name] = receipt["Hashes"]["sha256"]
                verified_download(remote, path, part_digests[path.name])
                with np.load(path) as saved:
                    if json.loads(saved["identity"].item()) != identity:
                        raise ValueError("reader-vote resume identity differs")
                    measurements = json.loads(saved["measurements"].item())
                records = load_vote_archive(path)
                if list(records) != [row["nodule_uid"] for row in block]:
                    raise ValueError("reader-vote checkpoint has a different crop schedule")
            else:
                records, measurements = {}, []
                for row in block:
                    uid, readers = row["nodule_uid"], int(row["n_readers"])
                    if readers == 1:
                        records[uid] = (1, np.empty(0, dtype=np.int32), np.empty(0, dtype=np.uint8))
                        continue
                    with archive.extractfile(f"data/processed/masks/{uid}.npz") as source, native.open("wb") as target:
                        shutil.copyfileobj(source, target)
                    measured, votes = reconstruct_votes(native, nodule_cache_path(uid), row, scans, annotations)
                    if not measured["native_exact"] or not measured["cached_exact"]:
                        raise ValueError(f"reconstructed reader votes disagree with binary training target {uid}")
                    flat = votes.ravel()
                    positions = np.flatnonzero(flat)
                    records[uid] = (readers, positions, flat[positions])
                    measurements.append(measured)
                write_targets(path, records, identity, measurements)
                part_digests[path.name] = publish(path)
            completed.update(records)
            all_measurements.extend(measurements)
            print(f"READER_VOTE_TARGETS prepared={len(completed)} multireader={len(all_measurements)}", flush=True)

    final = work / "reader-vote-targets.npz"
    write_targets(final, completed, identity, all_measurements)
    if len(load_vote_archive(final)) != UPDATES:
        raise ValueError("the final target archive has incomplete coverage")
    final_digest = publish(final)
    receipt = {**identity, "targets_sha256": final_digest, "targets_bytes": final.stat().st_size,
               "parts_sha256": part_digests, "cases": len(completed), "multireader_cases": len(all_measurements),
               "fractional_cases": sum(row["fractional_vote_fraction"] > 0 for row in all_measurements),
               "elapsed_seconds": time.monotonic() - started}
    report = work / "reader-vote-targets.json"
    report.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    publish(report)


if __name__ == "__main__":
    main()
