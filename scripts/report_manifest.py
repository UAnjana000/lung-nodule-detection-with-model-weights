"""Print the manifest status table that `MODEL.md` records (step 03).

Reads `data/manifests/scans.parquet` and prints, as text tables only:

* row counts and readability per dataset;
* the per-dataset geometry summary (slices, spacing, slice thickness);
* every unreadable scan with its error, so "Known issues" can quote it verbatim;
* the LUNA16 join outcome and annotation counts.

This is a reporting tool, not a pipeline stage: it never writes anything under `data/`.

    `python scripts/report_manifest.py`
    `python scripts/report_manifest.py --data-dir /path/to/data`
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def main(argv: list[str] | None = None) -> int:
    import pandas as pd

    from lungscope.settings import get_settings

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    args = parser.parse_args(argv)

    settings = get_settings()
    data_dir = args.data_dir or settings.data_dir
    path = args.manifest or (data_dir / "manifests" / "scans.parquet")
    if not path.is_file():
        print(f"no manifest at {path}")
        return 1

    frame = pd.read_parquet(path)
    frame["readable"] = frame["readable"].fillna(False).astype(bool)

    print(f"manifest: {path}")
    print(f"rows    : {len(frame):,}")

    print("\n-- rows by dataset and readability " + "-" * 30)
    counts = frame.groupby(["dataset", "readable"], dropna=False).size().rename("scans")
    print(counts.to_string())

    print("\n-- geometry per dataset " + "-" * 41)
    summary = frame.groupby("dataset")[["n_slices", "spacing_x", "spacing_y", "spacing_z"]].describe()
    print(summary.T.to_string(float_format=lambda v: f"{v:8.3f}"))

    print("\n-- slice thickness source " + "-" * 37)
    if "slice_thickness_source" in frame:
        print(frame.groupby(["dataset", "slice_thickness_source"]).size().to_string())

    print("\n-- LUNA16 join " + "-" * 49)
    if "is_from_luna" in frame:
        luna = frame[frame["is_from_luna"]]
        matched = int((luna["patient_id"].astype(str) != "").sum())
        print(f"LUNA16 volumes        : {len(luna):,}")
        print(f"matched to LIDC patient: {matched:,}")
        annotated = int((luna["n_annotations"] > 0).sum())
        print(f"series with annotations: {annotated:,}")
        print(f"total annotations      : {int(luna['n_annotations'].sum()):,}")

    unreadable = frame[~frame["readable"]]
    print(f"\n-- unreadable scans ({len(unreadable)}) " + "-" * 40)
    if len(unreadable):
        print(unreadable[["dataset", "patient_id", "series_uid", "error"]].to_string(index=False))
    else:
        print("none")

    _report_luna_cross_reference(frame, unreadable, data_dir)
    return 0


def _report_luna_cross_reference(frame, unreadable, data_dir: Path) -> None:
    """How the unreadable scans sit against the LUNA16 lists and the bundle's training set.

    601 series carry a nodule >= 3 mm and appear in `annotations.csv`; all 888 appear in
    `candidates.csv`. An unreadable scan inside those lists breaks a later step, so the
    three counts have to be printed rather than assumed.
    """
    import pandas as pd

    luna_root = data_dir / "raw" / "luna16"
    annotated, candidates = set(), set()
    annotations_csv = luna_root / "annotations.csv"
    candidates_csv = luna_root / "candidates.csv"
    if annotations_csv.is_file():
        annotated = set(pd.read_csv(annotations_csv)["seriesuid"].astype(str))
    if candidates_csv.is_file():
        candidates = set(pd.read_csv(candidates_csv)["seriesuid"].astype(str))

    listing = data_dir / "manifests" / "bundle_train_series.txt"
    bundle_train = set()
    if listing.is_file():
        bundle_train = {
            line.strip() for line in listing.read_text(encoding="utf-8").splitlines() if line.strip()
        }

    bad_uids = set(unreadable["series_uid"].astype(str))
    print("\n-- unreadable against the LUNA16 lists " + "-" * 25)
    in_annotations = bad_uids & annotated
    in_candidates = bad_uids & candidates
    in_bundle = bad_uids & bundle_train
    print(f"annotations.csv (601 series) : {len(annotated):5d}   unreadable overlap {len(in_annotations)}")
    print(f"candidates.csv  (888 series) : {len(candidates):5d}   unreadable overlap {len(in_candidates)}")
    print(f"bundle training (folds 1-9)  : {len(bundle_train):5d}   unreadable overlap {len(in_bundle)}")
    for label, members in (
        ("annotations.csv", in_annotations),
        ("candidates.csv", in_candidates),
        ("bundle training", in_bundle),
    ):
        if members:
            print(f"  in {label}: " + ", ".join(sorted(members)))


if __name__ == "__main__":
    raise SystemExit(main())
