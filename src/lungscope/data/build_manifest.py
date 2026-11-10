"""Build the scan manifest and write it to `data/manifests/scans.parquet`.

This is the command-line front end for :mod:`lungscope.data.manifest`; the module holds the
logic and stays importable without pandas installed at import time.

    `python -m lungscope.data.build_manifest`
    `python -m lungscope.data.build_manifest --no-deep`      # list only, do not open scans

On the instance the data root arrives through `LUNGSCOPE_DATA_DIR`, exported by
`scripts/remote_env.sh`; this module never names the mount point itself.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from lungscope.settings import get_settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--no-deep", action="store_true", help="do not open each scan")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    from lungscope.data.manifest import (
        build_manifest,
        match_luna_to_lidc,
        merge_luna_annotations,
        save_manifest,
    )

    settings = get_settings()
    data_dir = args.data_dir or settings.data_dir
    out = args.out or (data_dir / "manifests" / "scans.parquet")

    started = time.time()
    print(f"data dir : {data_dir}")
    print(f"deep     : {not args.no_deep}")

    frame = build_manifest(data_dir, deep=not args.no_deep)
    print(f"rows     : {len(frame):,}  ({time.time() - started:.1f}s)")

    lidc = frame[frame["is_lidc"].astype(bool)]
    luna = frame[frame["is_from_luna"].astype(bool)]
    print(f"lidc     : {len(lidc):,} series, {lidc['patient_id'].nunique():,} patients")
    print(f"luna16   : {len(luna):,} volumes")

    merged = match_luna_to_lidc(frame)
    matched = int((merged[merged["is_from_luna"].astype(bool)]["patient_id"].astype(str) != "").sum())
    print(f"matched  : {matched:,} of {len(luna):,} LUNA16 volumes")

    annotations = data_dir / "raw" / "luna16" / "annotations.csv"
    if annotations.is_file():
        import pandas as pd

        merged = merge_luna_annotations(merged, pd.read_csv(annotations))
        print(f"annotated: {int(merged['n_annotations'].sum())} LUNA16 annotations attached")

    save_manifest(merged, out)
    print(f"saved    : {out}")

    unreadable = merged[~merged["readable"].fillna(False).astype(bool)]
    if len(unreadable):
        print(f"UNREADABLE: {len(unreadable)} scans")
        for row in unreadable.head(20).itertuples():
            print(f"  {row.series_uid}  {row.error}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
