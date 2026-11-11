"""Which series the detector cache could not resample, and why.

6 of 863 train/val series failed with a `BadGeometry` that is a property of the data, not of
the code: duplicated slice positions, or a gap in the middle of the stack. `check_regular_spacing`
exists precisely to refuse those, so the honest outcome is "not cached, and recorded". This
script prints the failures next to the manifest's own `readable` flag, so we can tell a genuine
data defect from a manifest that wrongly claimed a scan was usable.
"""

from __future__ import annotations

import sys
from pathlib import Path


def main() -> int:
    import pandas as pd

    from lungscope.config import get_config
    from lungscope.data.splits import load_split
    from lungscope.settings import get_settings

    settings = get_settings()
    manifest = pd.read_parquet(settings.manifests_dir / "scans.parquet")
    detector = get_config().cache_dir("detector")
    present = {p.name[: -len(".nii.gz")] for p in detector.glob("*.nii.gz")}

    rows = []
    for split in ("train", "val"):
        patients = set(load_split(split)["patient_id"].astype(str))
        subset = manifest[manifest["patient_id"].astype(str).isin(patients)]
        for row in subset.itertuples():
            if str(row.series_uid) not in present:
                rows.append(
                    {
                        "split": split,
                        "series_uid": str(row.series_uid),
                        "patient_id": str(row.patient_id),
                        "readable": bool(getattr(row, "readable", True)),
                        "n_slices": int(getattr(row, "n_slices", 0) or 0),
                        "spacing_z": float(getattr(row, "spacing_z", 0.0) or 0.0),
                    }
                )

    print(f"cached {len(present):,} series; {len(rows)} train/val series not cached")
    if rows:
        frame = pd.DataFrame(rows)
        print(frame.to_string(index=False))
        print()
        print("marked readable in the manifest:", int(frame["readable"].sum()), "of", len(frame))
    return 0


if __name__ == "__main__":
    sys.exit(main())
