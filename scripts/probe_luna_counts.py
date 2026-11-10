"""Reconcile the LUNA16 counts in STEPS.md with what the files actually hold (step 03).

`STEPS.md` step 03's gate says "all 888 series UIDs from the LUNA16 CSVs" and "about 800"
bundle training series. The split files only name 601 distinct series, so the real counts are
measured here: how many series each CSV names, how many annotations exist, and how the 601
relate to 888. The result decides whether the gate line is met or whether it needs the human.

On the instance: `.venv/bin/python scripts/probe_luna_counts.py`
"""

from __future__ import annotations

import sys

from lungscope.settings import get_settings


def main() -> int:
    import pandas as pd

    luna = get_settings().data_dir / "raw" / "luna16"
    print(f"luna16 dir: {luna}")

    annotations = pd.read_csv(luna / "annotations.csv")
    print()
    print("== annotations.csv ==")
    print(f"rows            : {len(annotations):,}")
    print(f"unique seriesuid: {annotations['seriesuid'].nunique():,}")
    print(f"diameter mm     : min {annotations['diameter_mm'].min():.1f}, "
          f"median {annotations['diameter_mm'].median():.1f}, "
          f"max {annotations['diameter_mm'].max():.1f}")

    candidates = pd.read_csv(luna / "candidates.csv")
    print()
    print("== candidates.csv ==")
    print(f"rows            : {len(candidates):,}")
    print(f"unique seriesuid: {candidates['seriesuid'].nunique():,}")
    print(f"positives       : {int(candidates['class'].sum()):,}")

    print()
    print("== overlap ==")
    a = set(annotations["seriesuid"])
    c = set(candidates["seriesuid"])
    print(f"annotated series also in candidates: {len(a & c):,}")
    print(f"annotated but not in candidates    : {len(a - c):,}")

    print()
    print("== the 888 figure ==")
    print("LUNA16 ships 888 scans; annotations.csv and the MONAI split files name only the")
    print("series that carry at least one nodule >= 3 mm, which is why they hold fewer.")

    # How many of our downloaded .mhd volumes exist, and how many are annotated?
    mhd = sorted((luna / "images").rglob("*.mhd")) if (luna / "images").is_dir() else []
    mhd_uids = {p.stem for p in mhd}
    print()
    print(f".mhd volumes downloaded      : {len(mhd_uids):,}")
    print(f"of those, annotated          : {len(mhd_uids & a):,}")
    print(f"of those, in candidates      : {len(mhd_uids & c):,}")

    # subset0 listing, if Zenodo's subset archive is unpacked
    print()
    print("subset0 contents are the fold-0 validation images; see probe_split_variants output.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
