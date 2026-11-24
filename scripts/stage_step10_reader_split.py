"""Freeze a patient-disjoint Step 10 extension using only original train/val membership."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

from lungscope.data.splits import _draw


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        original = list(csv.DictReader(stream))
    counts = {row["patient_id"]: int(row["n_nodules"]) for row in original}
    if len(counts) != len(original):
        raise ValueError(f"duplicate patient in {path}")
    return counts


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=Path("splits"))
    parser.add_argument("--out", type=Path, default=Path("splits/step10-reader-expanded-v1"))
    args = parser.parse_args()
    train, validation = (rows(args.original / f"{name}.csv") for name in ("train", "val"))
    if train.keys() & validation.keys() or len(validation) <= 30:
        raise ValueError("original patient membership is invalid")
    moved = set(_draw(sorted(validation), validation, 30, random.Random(317)))
    expanded = {**train, **{patient: validation[patient] for patient in moved}}
    remaining = {patient: count for patient, count in validation.items() if patient not in moved}
    if len(moved) != 30 or expanded.keys() & remaining.keys() or expanded.keys() | remaining.keys() != train.keys() | validation.keys():
        raise ValueError("expanded allocation violates the frozen train/validation boundary")
    args.out.mkdir(parents=True, exist_ok=False)
    for name, membership in (("train", expanded), ("val", remaining)):
        with (args.out / f"{name}.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("patient_id", "n_nodules"))
            writer.writerows(sorted(membership.items()))
    provenance = {
        "version": "step10-reader-expanded-v1", "seed": 317, "transfer_count": 30,
        "original_sha256_lf": {name: digest(args.original / f"{name}.csv") for name in ("train", "val")},
        "experimental_sha256_lf": {name: digest(args.out / f"{name}.csv") for name in ("train", "val")},
        "original": {name: {"patients": len(items), "annotations": sum(items.values())}
                     for name, items in (("train", train), ("validation", validation))},
        "experimental": {name: {"patients": len(items), "annotations": sum(items.values())}
                         for name, items in (("train", expanded), ("validation", remaining))},
        "moved_patients": sorted(moved),
    }
    with (args.out / "provenance.json").open("x", newline="\n", encoding="utf-8") as stream:
        json.dump(provenance, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({key: provenance[key] for key in ("version", "original", "experimental")}, indent=2))


if __name__ == "__main__":
    main()
