"""Smoke-check the manifest pipeline on whatever data is present (step 03).

Opening 1,018 DICOM series takes minutes, so this runs the same code on a small sample first:
the column contract, the LUNA16-to-LIDC join and the pair comparison. When it passes, the
full `python -m lungscope.data.build_manifest` is safe to start.

On the instance: `.venv/bin/python scripts/smoke_manifest.py`
"""

from __future__ import annotations

import sys
from pathlib import Path

from lungscope.data.manifest import (
    MANIFEST_COLUMNS,
    build_manifest,
    compare_luna_to_lidc,
    match_luna_to_lidc,
    read_scan_into,
    Row,
)
from lungscope.settings import get_settings


def main() -> int:
    settings = get_settings()
    print(f"data dir: {settings.data_dir}")

    frame = build_manifest(settings.data_dir, deep=False)
    print(f"rows (shallow): {len(frame):,}")
    if list(frame.columns) != MANIFEST_COLUMNS:
        print(f"COLUMN MISMATCH\n  got     : {list(frame.columns)}\n  expected: {MANIFEST_COLUMNS}")
        return 1
    print(f"columns: {len(frame.columns)} (contract satisfied)")

    lidc = frame[frame["is_lidc"].astype(bool)]
    luna = frame[frame["is_from_luna"].astype(bool)]
    print(f"lidc series: {len(lidc):,}   luna16 volumes: {len(luna):,}")

    merged = match_luna_to_lidc(frame)
    matched = merged[merged["is_from_luna"].astype(bool) & (merged["patient_id"].astype(str) != "")]
    print(f"matched LUNA16: {len(matched):,}")

    if len(lidc) and len(luna):
        row = merged[merged["is_from_luna"].astype(bool)].iloc[0]
        probe = Row(
            dataset="luna16",
            patient_id=str(row["patient_id"]),
            study_uid="",
            series_uid=str(row["series_uid"]),
            path=str(row["path"]),
            format="mhd",
            is_from_luna=True,
        )
        probe = read_scan_into(probe)
        print(f"opened {probe.series_uid}: slices={probe.n_slices} readable={probe.readable}")
        if not probe.readable:
            print(f"  error: {probe.error}")

        partner = lidc[lidc["series_uid"].astype(str) == str(row["series_uid"])]
        if len(partner):
            result = compare_luna_to_lidc(Path(row["path"]), Path(partner.iloc[0]["path"]))
            print(f"pair check: {result}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
