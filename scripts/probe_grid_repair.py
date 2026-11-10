"""Test whether a rejected LIDC series can be repaired from its own DICOM ordering.

Three things can be wrong with a slice sequence, and only one is repairable without inventing
data:

1. **slot count equals slice count, but some positions repeat.** Then every slice exists and
   only a few ``ImagePositionPatient`` values are wrong. The modal spacing and the
   ``InstanceNumber`` order together determine the intended grid, and the repair is checkable:
   the slices whose positions are already right must already sit on that grid.
2. **slot count is below slice count.** Slices are missing. Filling them would be
   interpolation presented as data, so the series must be excluded.
3. **coordinates jump, `InstanceNumber` order disagrees with position order.** The two
   orderings contradict each other and neither can be trusted; exclude.

This probe reports, per series, the class, the implied grid, how many slices already agree with
it, and the largest correction the repair would apply -- so the decision rests on numbers.

    `python scripts/probe_grid_repair.py --from-manifest`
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


def _slices(folder: Path) -> list:
    import pydicom

    out = []
    for path in sorted(p for p in folder.rglob("*") if p.is_file() and not p.name.startswith(".")):
        payload = path.read_bytes()
        if len(payload) < MAGIC_END or payload[MAGIC_OFFSET:MAGIC_END] != b"DICM":
            continue
        dataset = pydicom.dcmread(io.BytesIO(payload), force=True)
        if "PixelData" in dataset and hasattr(dataset, "ImagePositionPatient"):
            out.append(dataset)
    return out


def classify(folder: Path) -> dict:
    datasets = _slices(folder)
    if not datasets:
        return {"class": "empty"}

    orientation = np.asarray(datasets[0].ImageOrientationPatient, dtype=np.float64)
    normal = np.cross(orientation[:3], orientation[3:])
    normal = normal / np.linalg.norm(normal)
    positions = np.asarray([np.asarray(d.ImagePositionPatient, dtype=np.float64) for d in datasets])
    z = positions @ normal
    instance = np.asarray(
        [float(getattr(d, "InstanceNumber", 0) or 0) for d in datasets], dtype=np.float64
    )

    unique = np.unique(np.round(z, 4))
    steps = np.diff(unique)
    modal = float(np.median(steps)) if steps.size else float("nan")
    n = len(datasets)

    # What the sequence would be if every slice were present at the modal spacing.
    expected_span = (n - 1) * modal
    actual_span = float(unique[-1] - unique[0])
    slots = actual_span / modal + 1 if modal else float("nan")

    # Does InstanceNumber order agree with position order?
    by_instance = np.argsort(instance, kind="stable")
    z_by_instance = z[by_instance]
    monotone = bool(np.all(np.diff(np.sort(z)) >= -1e-6))
    instance_consistent = bool(np.all(np.diff(z_by_instance) > -1e-6)) if n > 1 else True

    # The grid implied by the modal spacing, laid out in InstanceNumber order.
    grid = unique[0] + np.arange(n) * modal
    # A slice "already agrees" when its recorded position is on the grid within a quarter voxel.
    nearest = np.round((z - grid[0]) / modal)
    residual = np.abs(z - (grid[0] + nearest * modal))
    agrees = residual <= (modal * 0.25)
    # Only corrections inside the observed range are trustworthy.
    inside = (nearest >= 0) & (nearest <= n - 1)

    return {
        "class": "",
        "slices": n,
        "unique_positions": int(unique.size),
        "modal_step_mm": round(modal, 4),
        "actual_span_mm": round(actual_span, 3),
        "expected_span_mm": round(expected_span, 3),
        "span_deficit_mm": round(expected_span - actual_span, 3),
        "slots_implied": round(slots, 3),
        "missing_slices_est": round(n - slots, 3) if modal else float("nan"),
        "positions_ascending": monotone,
        "instance_order_agrees": instance_consistent,
        "slices_on_grid": int(agrees.sum()),
        "slices_off_grid": int((~agrees).sum()),
        "off_grid_inside_range": int((~agrees & inside).sum()),
        "max_correction_mm": round(float(residual.max()), 4),
    }


def verdict(info: dict) -> str:
    if info.get("class") == "empty":
        return "empty"
    deficit = info["missing_slices_est"]
    if deficit > 0.5:
        return "EXCLUDE (slices missing; filling them would be interpolation)"
    if not info["instance_order_agrees"]:
        return "EXCLUDE (InstanceNumber and position order disagree)"
    if info["slices_off_grid"] == 0:
        return "readable already"
    if info["off_grid_inside_range"] == info["slices_off_grid"]:
        return "REPAIRABLE (every off-grid slice maps onto an in-range grid slot)"
    return "EXCLUDE (off-grid slices would need a position outside the series)"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-manifest", action="store_true")
    args = parser.parse_args(argv)

    import pandas as pd

    from lungscope.settings import get_settings

    data_dir = get_settings().data_dir
    frame = pd.read_parquet(data_dir / "manifests" / "scans.parquet")
    bad = frame[~frame["readable"].fillna(False).astype(bool)]
    root = data_dir / "raw" / "lidc_idri"
    folders = {p.name: p for p in root.rglob("*") if p.is_dir()}

    for row in bad.itertuples():
        uid = str(row.series_uid)
        folder = folders.get(uid)
        print(f"\n=== {row.patient_id}  {uid}")
        if folder is None:
            print("  folder not found")
            continue
        info = classify(folder)
        for key, value in info.items():
            if key == "class":
                continue
            print(f"  {key:24s} {value}")
        print(f"  VERDICT                  {verdict(info)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
