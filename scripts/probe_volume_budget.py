"""List every cached nodule over the Step 06 10% + 12-voxel budget.

Reads ``processed/nodules`` only. Does not touch the detector cache.
Prints one JSON object per over-budget nodule and a one-line summary.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tarfile
from pathlib import Path


def _rclone(*args: str) -> None:
    cfg = "/root/.config/rclone/rclone.conf"
    subprocess.run(["rclone", *args, "--config", cfg], check=True)


def _restore_nodules(nodule_dir: Path) -> None:
    present = list(nodule_dir.glob("*.npz")) if nodule_dir.is_dir() else []
    if len(present) >= 2300:
        print(f"NODULES_LOCAL={len(present)}", flush=True)
        return
    print(f"NODULES_LOCAL={len(present)} restoring from Drive", flush=True)
    nodule_dir.mkdir(parents=True, exist_ok=True)
    stage = Path("/tmp/nodule_shards")
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True, exist_ok=True)
    _rclone(
        "copy",
        "gdrive:lungscope/caches/nodules/shards",
        str(stage),
        "--transfers",
        "4",
        "--drive-chunk-size",
        "64M",
        "--retries",
        "10",
        "--retries-sleep",
        "30s",
        "--tpslimit",
        "2",
    )
    for shard in sorted(stage.glob("shard_*.tar")):
        with tarfile.open(shard, "r") as handle:
            try:
                handle.extractall(nodule_dir, filter="data")
            except TypeError:
                handle.extractall(nodule_dir)
        shard.unlink(missing_ok=True)
    shutil.rmtree(stage, ignore_errors=True)
    print(f"NODULES_RESTORED={len(list(nodule_dir.glob('*.npz')))}", flush=True)


def main() -> int:
    import numpy as np
    import pandas as pd
    from lungscope.data.splits import load_split
    from lungscope.settings import get_settings

    data_dir = get_settings().data_dir
    nodule_dir = data_dir / "processed" / "nodules"
    _restore_nodules(nodule_dir)

    table_path = Path(os.environ.get("LUNGSCOPE_NODULE_TABLE", ""))
    if not table_path.is_file():
        table_path = get_settings().repo_root / "data" / "nodules.parquet"
    if not table_path.is_file():
        table_path = data_dir / "nodules.parquet"
    table = pd.read_parquet(table_path) if table_path.is_file() else None
    train = set(load_split("train")["patient_id"].astype(str))
    table_volume = {}
    table_patient = {}
    if table is not None:
        table_volume = dict(
            zip(table["nodule_uid"].astype(str), table["volume_mm3"].astype(float))
        )
        table_patient = dict(
            zip(table["nodule_uid"].astype(str), table["patient_id"].astype(str))
        )

    files = sorted(nodule_dir.glob("*.npz"))
    over_source: list[dict] = []
    over_table: list[dict] = []
    source_errors: list[float] = []
    table_errors: list[float] = []
    for index, path in enumerate(files, start=1):
        with np.load(path) as payload:
            mask = np.asarray(payload["mask"])
            spacing = np.asarray(payload["spacing_xyz"], dtype=np.float64)
            source = float(payload["source_volume_mm3"]) if "source_volume_mm3" in payload else 0.0
            patient = str(payload["patient_id"]) if "patient_id" in payload else table_patient.get(path.stem, "")
        voxel = float(np.prod(spacing))
        cached = float(mask.astype(bool).sum()) * voxel
        if source > 0:
            source_errors.append(abs(cached - source) / source)
            allowed = 0.10 * source + 12.0 * voxel
            gap = abs(cached - source) - allowed
            if gap > 1e-6:
                over_source.append(
                    {
                        "uid": path.stem,
                        "rule": "source_volume_mm3",
                        "patient_id": patient,
                        "cached": round(cached, 3),
                        "reference": round(source, 3),
                        "allowed": round(allowed, 3),
                        "over_mm3": round(gap, 3),
                        "rel": round(abs(cached - source) / source, 4),
                        "voxels": int(mask.astype(bool).sum()),
                        "voxel_mm3": round(voxel, 4),
                    }
                )
        original = table_volume.get(path.stem)
        if original is not None and original > 0 and patient in train:
            table_errors.append(abs(cached - original) / original)
            allowed = 0.10 * original + 12.0 * voxel
            gap = abs(cached - original) - allowed
            if gap > 1e-6:
                over_table.append(
                    {
                        "uid": path.stem,
                        "rule": "train_table_volume_mm3",
                        "patient_id": patient,
                        "cached": round(cached, 3),
                        "reference": round(float(original), 3),
                        "allowed": round(allowed, 3),
                        "over_mm3": round(gap, 3),
                        "rel": round(abs(cached - original) / float(original), 4),
                        "voxels": int(mask.astype(bool).sum()),
                        "voxel_mm3": round(voxel, 4),
                    }
                )
        if index % 400 == 0:
            print(f"SCANNED={index}/{len(files)}", flush=True)

    def _median(values: list[float]) -> float:
        return float(np.median(values)) if values else 0.0

    summary = {
        "files": len(files),
        "over_source": len(over_source),
        "over_train_table": len(over_table),
        "median_rel_source": round(_median(source_errors), 4),
        "median_rel_train_table": round(_median(table_errors), 4),
        "max_over_source_mm3": max((row["over_mm3"] for row in over_source), default=0),
        "max_over_table_mm3": max((row["over_mm3"] for row in over_table), default=0),
    }
    print("VOLUME_BUDGET_SUMMARY " + json.dumps(summary), flush=True)
    for row in sorted(over_source, key=lambda item: -item["over_mm3"]):
        print("OVER_SOURCE " + json.dumps(row), flush=True)
    for row in sorted(over_table, key=lambda item: -item["over_mm3"]):
        print("OVER_TABLE " + json.dumps(row), flush=True)
    Path("/tmp/volume_budget.json").write_text(
        json.dumps({"summary": summary, "over_source": over_source, "over_table": over_table}, indent=2),
        encoding="utf-8",
    )
    print("VOLUME_BUDGET_OK=yes", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
