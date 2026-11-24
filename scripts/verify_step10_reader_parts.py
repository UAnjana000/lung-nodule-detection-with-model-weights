"""Verify downloaded reader-mask parts against Colab receipts and frozen validation."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from audit_ground_glass_annotations import ORIGINAL_CASE_SHA
from prepare_segmenter_reader_study import DATABASE_SHA, SESSION_MAP_SHA, TABLE_SHA, group_reader_masks, load_masks

from lungscope.data.detector_shards import sha256_file


PART_RECEIPT = re.compile(r"READER_STUDY_PUBLISHED (individual-\d{4}\.npz) ([0-9a-f]{64})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parts", type=Path)
    parser.add_argument("publication_log", type=Path)
    parser.add_argument("frozen_cases", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if sha256_file(args.frozen_cases) != ORIGINAL_CASE_SHA:
        raise ValueError("the frozen validation predictions differ")
    frozen = {row["nodule_uid"]: row["patient_id"] for row in json.loads(args.frozen_cases.read_bytes())}
    published = {}
    for name, digest in PART_RECEIPT.findall(args.publication_log.read_text(encoding="utf-8-sig")):
        if published.setdefault(name, digest) != digest:
            raise ValueError(f"conflicting publication receipts for {name}")

    verified, records = {}, {}
    identity = None
    expected_sources = (TABLE_SHA, DATABASE_SHA, SESSION_MAP_SHA)
    for part in sorted(args.parts.glob("individual-*.npz")):
        expected_name = f"individual-{len(records):04d}.npz"
        if part.name != expected_name or part.name not in published:
            raise ValueError(f"expected next published archive {expected_name}, found {part.name}")
        digest = sha256_file(part)
        if digest != published[part.name]:
            raise ValueError(f"the archive digest differs for {part.name}")
        part_identity, block = load_masks(part)
        if identity is None:
            identity = part_identity
        sources = (part_identity.get("table_sha256"), part_identity.get("pylidc_sha256"),
                   part_identity.get("xml_reader_sessions_sha256"))
        if part_identity != identity or sources != expected_sources:
            raise ValueError(f"reader archive source identity differs for {part.name}")
        if len(block) != min(64, 2388 - len(records)) or records.keys() & block.keys():
            raise ValueError(f"unexpected count or repeated crop IDs in {part.name}")
        for uid, record in block.items():
            sessions = record["reader_sessions"]
            annotations = record["reader_annotation_ids"]
            assigned = record["annotation_reader_sessions"]
            if (not record["native_exact"] or not record["cached_exact"] or len(annotations) != len(assigned)
                or len(set(annotations)) != len(annotations) or len(sessions) != record["n_readers"]
                or sessions != sorted(set(assigned))):
                raise ValueError(f"consensus or reader grouping differs for {uid}")
            annotation_sessions = {str(key): value for key, value in zip(annotations, assigned, strict=True)}
            rebuilt = group_reader_masks(record, annotation_sessions)
            if not np.array_equal(rebuilt["bits"], record["bits"]) or np.any(np.diff(record["positions"]) <= 0):
                raise ValueError(f"grouped mask bits or voxel positions differ for {uid}")
            if record["source_split"] not in ("train", "val"):
                raise ValueError(f"unexpected source split for {uid}")
            if (record["source_split"] == "val") != (uid in frozen) or (
                uid in frozen and record["patient_id"] != frozen[uid]
            ):
                raise ValueError(f"frozen validation membership differs for {uid}")
        records.update(block)
        verified[part.name] = digest
    if not records:
        raise ValueError("no published reader-mask parts were downloaded")

    validation = {uid: frozen[uid] for uid in records if uid in frozen}
    if len(records) == 2388 and validation != frozen:
        raise ValueError("the complete reader archive is missing frozen validation crops")
    report = {"identity": identity, "parts": verified, "crops": len(records), "validation_crops": len(validation),
              "validation_patients": len(set(validation.values())), "missing_validation_crops": len(frozen) - len(validation),
              "independent_readers": sum(row["n_readers"] for row in records.values()),
              "raw_annotations": sum(len(row["reader_annotation_ids"]) for row in records.values()),
              "frozen_validation_sha256": ORIGINAL_CASE_SHA}
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"READER_PARTS_VERIFIED {len(records)}/2388 validation={len(validation)}/{len(frozen)} "
          f"{args.out} {sha256_file(args.out)}", flush=True)


if __name__ == "__main__":
    main()
