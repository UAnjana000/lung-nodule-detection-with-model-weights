"""Characterise the slice-position defects in the rejected LIDC-IDRI series.

`load_scan` refuses nine LIDC series, and pylidc reads all nine, so the pixels are fine and
only the slice geometry is wrong. Before writing any repair, this probe measures what
actually differs, so the repair is chosen from evidence:

For every repeated ``ImagePositionPatient``:

* both ``SOPInstanceUID``s, ``InstanceNumber``s and the exact (unrounded) position;
* the mean absolute HU difference between the two slices;
* for each of them, the same difference against every other slice in the series, which
  says whether one of the pair is a copy of another slice carrying a wrong position.

For every non-modal gap: the position pair, the gap, and how many slices the gap could hold
at the modal spacing.

    `python scripts/probe_slice_defects.py [<series_uid> ...]`
    `python scripts/probe_slice_defects.py --from-manifest`
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

MAGIC_OFFSET = 128
MAGIC_END = MAGIC_OFFSET + 4


def _load_slices(folder: Path) -> list:
    import pydicom

    datasets = []
    for path in sorted(p for p in folder.rglob("*") if p.is_file() and not p.name.startswith(".")):
        payload = path.read_bytes()
        if len(payload) < MAGIC_END or payload[MAGIC_OFFSET:MAGIC_END] != b"DICM":
            continue
        dataset = pydicom.dcmread(io.BytesIO(payload), force=True)
        if "PixelData" in dataset and hasattr(dataset, "ImagePositionPatient"):
            datasets.append(dataset)
    return datasets


def analyse(folder: Path) -> None:
    datasets = _load_slices(folder)
    if not datasets:
        print("  no slices")
        return

    orientation = np.asarray(datasets[0].ImageOrientationPatient, dtype=np.float64)
    normal = np.cross(orientation[:3], orientation[3:])
    positions = np.asarray(
        [np.asarray(d.ImagePositionPatient, dtype=np.float64) for d in datasets]
    )
    projected = positions @ (normal / np.linalg.norm(normal))

    order = np.argsort(projected)
    ordered = [datasets[i] for i in order]
    z = positions[order] @ (normal / np.linalg.norm(normal))

    print(f"  slices {len(ordered)}   span {z[-1] - z[0]:.4f} mm")
    print(f"  first z {z[0]:.4f}   last z {z[-1]:.4f}")

    steps = np.diff(z)
    modal = float(np.median(steps))
    print(f"  modal step {modal:.4f} mm")

    # --- repeated positions ---------------------------------------------------
    repeated = []
    i = 0
    while i < len(z):
        j = i + 1
        while j < len(z) and abs(z[j] - z[i]) < 1e-6:
            j += 1
        if j - i > 1:
            repeated.append((i, j))
        i = j

    print(f"  repeated positions: {len(repeated)}")
    for start, stop in repeated:
        members = ordered[start:stop]
        print(f"    z={z[start]:.6f}  group of {stop - start}")
        for member in members:
            print(
                f"      SOP ...{str(member.SOPInstanceUID)[-14:]}  "
                f"inst={getattr(member, 'InstanceNumber', '?')}  "
                f"file={getattr(member, 'filename', '?')}"
            )
        if len(members) == 2:
            a = members[0].pixel_array.astype(np.float32)
            b = members[1].pixel_array.astype(np.float32)
            print(f"      mean|a-b| between the pair : {np.abs(a - b).mean():.2f} HU")
            # Is either one a copy of a different slice? Smallest difference wins.
            for label, member in zip(("a", "b"), members, strict=False):
                pixels = member.pixel_array.astype(np.float32)
                best = sorted(
                    (
                        float(np.abs(pixels - other.pixel_array.astype(np.float32)).mean()),
                        index,
                    )
                    for index, other in enumerate(ordered)
                    if other is not member
                )[:3]
                print(
                    f"      {label} closest others: "
                    + ", ".join(f"idx{i}({d:.2f})" for d, i in best)
                )

    # --- non-modal gaps ------------------------------------------------------
    outliers = np.flatnonzero(np.abs(steps - modal) > 1e-3)
    print(f"  non-modal gaps: {len(outliers)}")
    for index in outliers:
        gap = float(steps[index])
        missing = (gap / modal) - 1.0
        print(
            f"    idx {index} -> {index + 1}: {z[index]:.4f} -> {z[index + 1]:.4f} "
            f"gap {gap:.4f} mm  (modal {modal:.4f}, implies {gap / modal:.3f} slots, "
            f"~{gap / modal - 1:.2f} missing)"
        )
        print(
            f"      inst={getattr(ordered[index], 'InstanceNumber', '?')} -> "
            f"{getattr(ordered[index + 1], 'InstanceNumber', '?')}  "
            f"so the sequence is "
            f"{[str(getattr(ordered[k], 'InstanceNumber', '?')) for k in range(max(0, index - 2), min(len(ordered), index + 4))]}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series", nargs="*")
    parser.add_argument("--from-manifest", action="store_true")
    args = parser.parse_args(argv)

    from lungscope.settings import get_settings

    root = get_settings().data_dir / "raw" / "lidc_idri"
    series = list(args.series)
    if args.from_manifest or not series:
        import pandas as pd

        frame = pd.read_parquet(get_settings().data_dir / "manifests" / "scans.parquet")
        bad = frame[~frame["readable"].fillna(False).astype(bool)]
        series.extend(bad["series_uid"].astype(str).tolist())

    folders = {p.name: p for p in root.rglob("*") if p.is_dir()}
    for uid in series:
        folder = folders.get(uid)
        print(f"\n=== {uid}")
        if folder is None:
            print("  folder not found")
            continue
        analyse(folder)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
