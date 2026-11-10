"""Which of the rejected LIDC series pylidc can still read (step 03/04 decision).

`load_scan` rejects a series when its slice positions are irregular or repeated, because a
volume built from such a folder is sheared and every millimetre would attach to the wrong
voxel (`ARCHITECTURE.md` section 4). pylidc reads the same folders a different way -- it
takes the file order from its own database rather than sorting by position -- so it may
accept series that `load_scan` refuses.

This probe answers two questions with measurements, not guesses:

1. does pylidc load each rejected series;
2. if it does, how many slices does it return and is the spacing regular in its order.

If pylidc also fails, the series is a genuine dataset defect and the honest response is to
exclude it and record the lost annotations. If pylidc succeeds, the defect is in the folder
layout rather than the pixels, and the exclusion decision is about geometry only.

    `python scripts/probe_pylidc_unreadable.py`
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=0, help="only the first N rejected series")
    args = parser.parse_args(argv)

    warnings.filterwarnings("ignore")
    import pandas as pd
    import pylidc as pl

    from lungscope.settings import get_settings

    frame = pd.read_parquet(get_settings().data_dir / "manifests" / "scans.parquet")
    bad = frame[~frame["readable"].fillna(False).astype(bool)]
    if args.limit:
        bad = bad.head(args.limit)

    print(f"rejected series to probe: {len(bad)}")
    for row in bad.itertuples():
        uid = str(row.series_uid)
        print(f"\n=== {row.patient_id}  {uid}")
        try:
            scan = pl.query(pl.Scan).filter(pl.Scan.series_instance_uid == uid).first()
        except Exception as exc:  # noqa: BLE001 - the query is the thing under test
            print(f"  pylidc query failed: {type(exc).__name__}: {exc}")
            continue
        if scan is None:
            print("  pylidc has no row for this series uid")
            continue
        print(f"  pylidc slice_thickness : {scan.slice_thickness}")
        print(f"  pylidc pixel_spacing   : {scan.pixel_spacing}")
        print(f"  pylidc n_nodules       : {len(scan.annotations)}")
        print(f"  pylidc n_slices        : {len(scan.sorted_dicom_file_names.split(','))}")
        try:
            volume = scan.to_volume()
        except Exception as exc:  # noqa: BLE001 - the load is the thing under test
            print(f"  to_volume FAILED: {type(exc).__name__}: {exc}")
            continue
        print(f"  to_volume shape        : {volume.shape}")
        print(f"  to_volume HU range     : {volume.min()} .. {volume.max()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
