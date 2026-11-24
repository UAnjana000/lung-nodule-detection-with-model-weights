"""Retain every available reader mask for the frozen and expanded Step 10 study."""

from __future__ import annotations

import json
import shutil
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from audit_segmenter_reader_votes import reconstruct_votes
from colab_gate_e import verified_download
from colab_stage_c import _rclone
from colab_training_inputs import RESCUE_SHA

from lungscope.data.detector_shards import sha256_file
from lungscope.data.lidc import default_database, load_annotations
from lungscope.preprocess.pipeline import nodule_cache_path
from lungscope.settings import get_settings
from lungscope.train.nodule_data import nodule_records
from lungscope.train.reader_votes import load_vote_archive


STUDY_ROOT = "gdrive:lungscope/runs/segmenter/step10-reader-study-v1"
OUTPUT = f"{STUDY_ROOT}/xml-reader-v2"
CARDINALITY = np.asarray([i.bit_count() for i in range(256)], dtype=np.uint8)
DATABASE_SHA = "995989985bb17106808c40572ccac2ce0b6434b91283d4f773cdb967d47443cb"
TABLE_SHA = "f2872e363f58446a1f6751b292709f4ba3728137bc0d12938616ab9fdbb57ba9"
SESSION_MAP_SHA = "d46388841b343208c87a7ed96c39bb945dff3f1129068285380e6fa01f1b4bb7"
PREVIOUS_FIRST_PART_SHA = "b5ee858ae812a41b7a7937aae3c7b8a4c5140e92ab7ad7901ff3a5196cb35e5c"


def publish(path):
    remote = f"{OUTPUT}/{path.name}"
    _rclone("copyto", str(path), remote, "--immutable", "--checksum", "--tpslimit", "2")
    info = json.loads(_rclone("lsjson", remote, "--stat", "--hash", "--hash-type", "SHA-256").stdout)
    digest = sha256_file(path)
    if (info["Size"], info["Hashes"]["sha256"]) != (path.stat().st_size, digest):
        raise ValueError(f"reader study artifact differs on Drive: {path.name}")
    print(f"READER_STUDY_PUBLISHED {path.name} {digest}", flush=True)
    return digest


def write_masks(path, records, identity, *, individual):
    positions, value_vectors, raw_vectors, reader_counts, reference_counts, metadata = [], [], [], [], [], []
    for record in records.values():
        reader_counts.append(record["n_readers"])
        reference_counts.append(len(record["reader_annotation_ids"]))
        positions.append(record["positions"])
        value_vectors.append(record["bits"])
        raw_vectors.append(record["annotation_bits"])
        metadata.append({k: v for k, v in record.items() if k not in {"positions", "bits", "annotation_bits"}})
    bits = np.concatenate(value_vectors).astype(np.uint8)
    raw_bits = np.concatenate(raw_vectors).astype(np.uint8)
    arrays = {"nodule_uids": np.asarray(list(records)), "reader_counts": np.asarray(reader_counts, dtype=np.uint8),
              "offsets": np.asarray([0, *np.cumsum([len(x) for x in positions])], dtype=np.int64),
              "indices": np.concatenate(positions).astype(np.int32), "votes": CARDINALITY[bits],
              "reference_counts": np.asarray(reference_counts, dtype=np.uint8), "reference_votes": CARDINALITY[raw_bits],
              "identity": np.asarray(json.dumps(identity, sort_keys=True)),
              "metadata": np.asarray(json.dumps(metadata, allow_nan=False))}
    if individual:
        arrays["reader_bits"] = bits
        arrays["annotation_bits"] = raw_bits
    np.savez_compressed(path, **arrays)


def load_masks(path):
    """Read per-reader bit masks from a verified individual-contour archive."""
    with np.load(path) as archive:
        ids = archive["nodule_uids"].tolist()
        meta = json.loads(archive["metadata"].item())
        offsets = archive["offsets"]
        positions = archive["indices"]
        bits = archive["reader_bits"]
        annotation_bits = archive["annotation_bits"] if "annotation_bits" in archive else bits
        identity = json.loads(archive["identity"].item())
    if (len(ids) != len(meta) or len(set(ids)) != len(ids) or len(offsets) != len(ids) + 1
        or offsets[0] != 0 or offsets[-1] != len(positions) or len(bits) != len(positions) or len(annotation_bits) != len(bits)
        or np.any(offsets[1:] < offsets[:-1]) or np.any((positions < 0) | (positions >= 128**3))):
        raise ValueError("invalid individual reader-mask inventory")
    records = {}
    for i, (uid, row) in enumerate(zip(ids, meta, strict=True)):
        interval = slice(offsets[i], offsets[i + 1])
        values = bits[interval]
        raw_values = annotation_bits[interval]
        count = len(row["reader_annotation_ids"])
        if (uid != row["nodule_uid"] or not 1 <= row["n_readers"] <= count <= 8
            or np.any((values == 0) | (values.astype(np.uint16) >= 2**row["n_readers"]))
            or np.any((raw_values == 0) | (raw_values.astype(np.uint16) >= 2**count))):
            raise ValueError(f"invalid individual reader masks for {uid}")
        records[uid] = {**row, "positions": positions[interval], "bits": values, "annotation_bits": raw_values}
    return identity, records


def group_reader_masks(record, annotation_sessions):
    sessions = [annotation_sessions[str(i)] for i in record["reader_annotation_ids"]]
    distinct = sorted(set(sessions))
    raw = record["annotation_bits"]
    grouped = np.zeros_like(raw, dtype=np.uint8)
    for index, session in enumerate(sessions):
        grouped |= ((raw & (1 << index)) != 0).astype(np.uint8) << distinct.index(session)
    return {**record, "n_readers": len(distinct), "reader_sessions": distinct,
            "annotation_reader_sessions": sessions, "bits": grouped}


def main():
    started = time.monotonic()
    settings = get_settings()
    variant = settings.splits_dir / "step10-reader-expanded-v1"
    original = {split: nodule_records(split) for split in ("train", "val")}
    expanded = {split: nodule_records(split, split_directory=variant) for split in ("train", "val")}
    if [len(group) for group in (*original.values(), *expanded.values())] != [1976, 412, 2059, 329]:
        raise ValueError("original or expanded reader study crop membership differs")
    by_uid = {r["uid"]: {"patient_id": r["patient"], "source_split": split}
              for split, rows in original.items() for r in rows}
    paths = (settings.data_dir / "nodules.parquet", Path("/tmp/jl_derived_rescue.tar"), default_database())
    if tuple(sha256_file(path) for path in paths) != (TABLE_SHA, RESCUE_SHA, DATABASE_SHA):
        raise ValueError("the reader annotation sources differ")
    table, rescue, database = paths
    data = pd.read_parquet(table, columns=["nodule_uid", "patient_id", "scan_id", "series_uid", "n_readers"])
    selected = data[data.nodule_uid.isin(by_uid)].sort_values(["scan_id", "nodule_uid"])
    rows = selected.to_dict("records")
    if len(rows) != len(by_uid) or any(row["patient_id"] != by_uid[row["nodule_uid"]]["patient_id"] for row in rows):
        raise ValueError("reader study inventory has an unexpected patient")
    scans, annotations = load_annotations(database, scan_ids=tuple(row["scan_id"] for row in rows))
    work = settings.runs_dir / "step10-reader-study-v1"
    work.mkdir(parents=True, exist_ok=True)
    mapping = work / "reader-session-map.json"
    verified_download(f"{STUDY_ROOT}/{mapping.name}", mapping, SESSION_MAP_SHA)
    session_receipt = json.loads(mapping.read_bytes())
    sessions = session_receipt["sessions"]
    if session_receipt["unmatched"] or any(str(a.annotation_id) not in sessions for group in annotations.values() for a in group):
        raise ValueError("the verified XML map is missing an eligible reader annotation")
    identity = {"study": "step10-reader-expanded-v1", "table_sha256": TABLE_SHA, "native_masks_sha256": RESCUE_SHA,
                "pylidc_sha256": DATABASE_SHA, "xml_reader_sessions_sha256": SESSION_MAP_SHA,
                "source_sha256": sha256_file(Path(__file__)),
                "reconstruction_sha256": sha256_file(Path(__file__).with_name("audit_segmenter_reader_votes.py")),
                "split_sha256": {name: sha256_file(variant / f"{name}.csv") for name in ("train", "val")}}
    existing = set(_rclone("lsf", OUTPUT, "--files-only", check=False).stdout.splitlines())
    all_masks, clusters, part_digests = {}, {}, {}
    native = work / "native-mask.npz"
    with tarfile.open(rescue) as archive:
        for offset in range(0, len(rows), 64):
            block = rows[offset:offset + 64]
            part = work / f"individual-{offset:04d}.npz"
            if part.name in existing:
                remote = f"{OUTPUT}/{part.name}"
                info = json.loads(_rclone("lsjson", remote, "--stat", "--hash", "--hash-type", "SHA-256").stdout)
                part_digests[part.name] = info["Hashes"]["sha256"]
                verified_download(remote, part, part_digests[part.name])
                found_identity, records = load_masks(part)
                if found_identity != identity or list(records) != [r["nodule_uid"] for r in block]:
                    raise ValueError("existing individual masks refer to a different cohort")
            elif offset == 0:
                previous = work / "verified-first-part-v1.npz"
                verified_download(f"{STUDY_ROOT}/individual-0000.npz", previous, PREVIOUS_FIRST_PART_SHA)
                _, recorded = load_masks(previous)
                if list(recorded) != [r["nodule_uid"] for r in block] or any(
                    not r["native_exact"] or not r["cached_exact"] for r in recorded.values()
                ):
                    raise ValueError("the previous raw contour part does not match the cohort")
                records = {uid: group_reader_masks(record, sessions) for uid, record in recorded.items()}
                write_masks(part, records, identity, individual=True)
                part_digests[part.name] = publish(part)
            else:
                records = {}
                for row in block:
                    uid = row["nodule_uid"]
                    row["source_split"] = by_uid[uid]["source_split"]
                    with archive.extractfile(f"data/processed/masks/{uid}.npz") as source, native.open("wb") as target:
                        shutil.copyfileobj(source, target)
                    receipt, packed = reconstruct_votes(native, nodule_cache_path(uid), row, scans, annotations,
                                                        individual=True, clusters_by_scan=clusters)
                    if not receipt["native_exact"] or not receipt["cached_exact"]:
                        raise ValueError(f"reader masks changed the original consensus for {uid}")
                    flat = packed.ravel()
                    positions = np.flatnonzero(flat)
                    record = {**receipt, "source_split": row["source_split"], "patient_id": row["patient_id"],
                              "positions": positions, "annotation_bits": flat[positions]}
                    records[uid] = group_reader_masks(record, sessions)
                write_masks(part, records, identity, individual=True)
                part_digests[part.name] = publish(part)
            all_masks.update(records)
            print(f"READER_STUDY progress={len(all_masks)}/{len(rows)}", flush=True)

    artifacts = {}
    individual = work / "individual-reader-masks.npz"
    write_masks(individual, all_masks, identity, individual=True)
    artifacts[individual.name] = publish(individual)
    for name, cohort in (("original", original), ("expanded", expanded)):
        destination = work / f"{name}-training-votes.npz"
        train = {case["uid"]: all_masks[case["uid"]] for case in cohort["train"]}
        write_masks(destination, train, identity, individual=False)
        if len(load_vote_archive(destination)) != len(train):
            raise ValueError("vote target archive is incomplete")
        artifacts[destination.name] = publish(destination)
    receipt = {**identity, "parts_sha256": part_digests, "artifacts_sha256": artifacts,
               "valid_crops": len(all_masks), "retained_reader_masks": sum(r["n_readers"] for r in all_masks.values()),
               "retained_annotation_masks": sum(len(r["reader_annotation_ids"]) for r in all_masks.values()),
               "elapsed_seconds": time.monotonic() - started}
    report = work / "reader-study-targets.json"
    report.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    publish(report)


if __name__ == "__main__":
    main()
