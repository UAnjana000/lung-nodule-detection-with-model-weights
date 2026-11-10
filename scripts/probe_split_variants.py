"""Compare the three LUNA16 split variants the bundle ships (step 03).

`dataset_fold*.json` exists three times: at the archive root, under `dicom_original/`, and
under `mhd_original/`. `STEPS.md` expects the bundle's training list to be about 800 series,
while the `mhd_original` variant only names 601 distinct series in total, so the variants are
compared before the writer is pointed at one of them.

On the instance: `.venv/bin/python scripts/probe_split_variants.py`
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from lungscope.settings import get_settings


def images(entries) -> list[str]:
    found = []
    for entry in entries or []:
        if isinstance(entry, str):
            found.append(entry)
        elif isinstance(entry, dict):
            for key in ("image", "seriesuid", "series_uid", "name"):
                if isinstance(entry.get(key), str):
                    found.append(entry[key])
                    break
    return found


def summarise(label: str, base: Path) -> dict:
    folds = {}
    train_all: list[str] = []
    val_all: list[str] = []
    for fold in range(10):
        path = base / f"dataset_fold{fold}.json"
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        train = images(payload.get("training"))
        val = images(payload.get("validation"))
        folds[fold] = (len(train), len(val))
        train_all += train
        val_all += val

    unique = sorted(set(train_all) | set(val_all))
    fold0_val = set(images(json.loads((base / "dataset_fold0.json").read_text(encoding="utf-8")).get("validation")))
    train_1_9 = sorted({uid for f in range(1, 10) for uid in images(
        json.loads((base / f"dataset_fold{f}.json").read_text(encoding="utf-8")).get("training"))})

    print(f"== {label} ({base}) ==")
    print(f"  per fold (train, val): {folds}")
    print(f"  unique series total  : {len(unique)}")
    print(f"  fold0 validation     : {len(fold0_val)}")
    print(f"  union train folds1-9 : {len(train_1_9)}")
    print(f"  of those, in fold0val: {len(set(train_1_9) & fold0_val)}")
    print(f"  train1-9 minus fold0 : {len(set(train_1_9) - fold0_val)}")
    print(f"  sample id            : {unique[0] if unique else '-'}")
    print()
    return {"label": label, "unique": len(unique), "train_1_9": len(train_1_9)}


def main() -> int:
    root = get_settings().data_dir / "raw" / "luna16" / "splits"
    variants = {}
    for candidate in sorted(root.rglob("dataset_fold0.json")):
        base = candidate.parent
        label = str(base.relative_to(root))
        if base.name in {"LUNA16_datasplit", "dicom_original", "mhd_original"} or base == root / "LUNA16_datasplit":
            summarise(label, base)

    print("monai config data_list_file_path references:")
    bundle = get_settings().data_dir / "bundles" / "lung_nodule_ct_detection"
    for cfg in ("train.json", "inference.json"):
        path = bundle / "configs" / cfg
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if "data_list_file_path" in line or "dataset_fold" in line:
                print(f"  {cfg}: {line.strip()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
