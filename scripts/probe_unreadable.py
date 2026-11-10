"""Diagnose LIDC-IDRI series that `load_scan` rejects (step 03 known-issues work).

`load_scan` raises :class:`BadGeometry` for two conditions, and this script says which one a
given series hits and why:

* duplicate slice positions -- two files claiming the same ``ImagePositionPatient``;
* irregular slice spacing -- a gap that is not the modal gap.

It prints, per series: file count, unique positions, how many positions repeat, the modal
spacing, and the outlier steps. If the repeats are exact duplicates of one SOPInstanceUID,
the series is one acquisition copied twice and de-duplication is the honest fix; if the
positions differ per SOPInstanceUID, the series really holds two acquisitions and must be
rejected rather than patched.

    `python scripts/probe_unreadable.py <series_uid> [<series_uid> ...]`
    `python scripts/probe_unreadable.py --from-manifest`
"""

from __future__ import annotations

import argparse
import io
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

MAGIC_OFFSET = 128
MAGIC_END = MAGIC_OFFSET + 4


def _blobs(folder: Path) -> list[tuple[str, bytes]]:
    files = sorted(p for p in folder.rglob("*") if p.is_file() and not p.name.startswith("."))
    out = []
    for path in files:
        payload = path.read_bytes()
        if len(payload) >= MAGIC_END and payload[MAGIC_OFFSET:MAGIC_END] == b"DICM":
            out.append((path.name, payload))
    return out


def describe(folder: Path, compare_duplicates: bool = False) -> dict:
    import pydicom

    found = _blobs(folder)
    datasets, unreadable_files = [], 0
    for _, payload in found:
        try:
            dataset = pydicom.dcmread(io.BytesIO(payload), force=True)
        except Exception:  # noqa: BLE001 - report, do not abort
            unreadable_files += 1
            continue
        if "PixelData" not in dataset or not hasattr(dataset, "ImagePositionPatient"):
            continue
        datasets.append(dataset)

    if not datasets:
        return {"files": len(found), "slices": 0, "note": "no pixel-data slices"}

    orientation = np.asarray(datasets[0].ImageOrientationPatient, dtype=np.float64)
    normal = np.cross(orientation[:3], orientation[3:])
    positions = np.asarray(
        [np.asarray(d.ImagePositionPatient, dtype=np.float64) for d in datasets]
    )
    projected = positions @ (normal / np.linalg.norm(normal))

    rounded = np.round(projected, 4)
    values, counts = np.unique(rounded, return_counts=True)
    duplicated = values[counts > 1]

    uids = Counter(str(getattr(d, "SOPInstanceUID", "")) for d in datasets)
    duplicated_uid_count = sum(1 for uid, n in uids.items() if n > 1 and uid)

    ordered = np.sort(values)
    steps = np.diff(ordered)
    modal = float(np.median(steps)) if steps.size else float("nan")
    outliers = [(float(ordered[i]), float(ordered[i + 1]), float(steps[i]))
                for i in np.flatnonzero(np.abs(steps - modal) > 1e-3)]

    duplicate_detail = _duplicate_detail(datasets, rounded, duplicated) if duplicated.size else []

    return {
        "files": len(found),
        "slices": len(datasets),
        "unreadable_files": unreadable_files,
        "unique_positions": int(values.size),
        "duplicated_positions": int(duplicated.size),
        "duplicated_sop_uids": duplicated_uid_count,
        "position_span_mm": float(ordered[-1] - ordered[0]) if ordered.size else 0.0,
        "modal_step_mm": modal,
        "n_outlier_steps": len(outliers),
        "outliers": outliers[:6],
        "duplicate_detail": duplicate_detail,
    }


def _duplicate_detail(datasets, rounded, duplicated) -> list[dict]:
    """For each repeated position: the two SOP UIDs and whether their pixels are identical.

    Two files at one ``z`` are either one acquisition copied twice (identical pixels, a
    de-duplication problem) or two acquisitions smuggled into one series UID (different
    pixels, a series that must stay rejected). The distinction decides the fix, so it is
    measured rather than assumed.
    """
    detail = []
    for position in duplicated:
        members = [d for d, p in zip(datasets, rounded, strict=False) if p == position]
        first = members[0]
        same_pixels = all(
            np.array_equal(first.pixel_array, other.pixel_array) for other in members[1:]
        )
        detail.append(
            {
                "position": float(position),
                "n_files": len(members),
                "sop_uids": [str(getattr(m, "SOPInstanceUID", ""))[-12:] for m in members],
                "instance_numbers": [str(getattr(m, "InstanceNumber", "")) for m in members],
                "pixels_identical": bool(same_pixels),
            }
        )
    return detail


def main(argv: list[str] | None = None) -> int:
    from lungscope.settings import get_settings

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series", nargs="*")
    parser.add_argument("--from-manifest", action="store_true")
    args = parser.parse_args(argv)

    settings = get_settings()
    root = settings.data_dir / "raw" / "lidc_idri"

    series = list(args.series)
    if args.from_manifest:
        import pandas as pd

        frame = pd.read_parquet(settings.data_dir / "manifests" / "scans.parquet")
        bad = frame[~frame["readable"].fillna(False).astype(bool)]
        series.extend(bad["series_uid"].astype(str).tolist())

    if not series:
        print("no series given; pass UIDs or --from-manifest")
        return 2

    folders = {p.name: p for p in root.rglob("*") if p.is_dir()}
    for uid in series:
        folder = folders.get(uid)
        if folder is None:
            print(f"{uid}: folder not found")
            continue
        info = describe(folder)
        print(f"\n=== {uid}")
        for key, value in info.items():
            if key == "duplicate_detail":
                continue
            print(f"  {key:20s} {value}")
        for entry in info.get("duplicate_detail", []):
            print(
                f"    z={entry['position']:.3f}  files={entry['n_files']}  "
                f"pixels_identical={entry['pixels_identical']}  "
                f"instance_numbers={entry['instance_numbers']}  uids=...{entry['sop_uids']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
