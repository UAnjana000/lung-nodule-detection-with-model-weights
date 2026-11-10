"""Count series per fold in the LUNA16 split JSONs (step 03).

`STEPS.md` expects the bundle's training list (folds 1-9) to be about 800 series with none in
`subset0`, which is fold 0's validation part. The first parser treated every entry of
`dataset_fold0.json` as subset0 and filtered everything away, so the real structure is
measured here before the writer is fixed.

On the instance: `.venv/bin/python scripts/probe_split_counts.py`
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


def main() -> int:
    root = get_settings().data_dir / "raw" / "luna16" / "splits"
    candidates = sorted(root.rglob("mhd_original"))
    print(f"mhd_original dirs: {[str(p.relative_to(root)) for p in candidates]}")
    if not candidates:
        print("not found")
        return 1
    base = candidates[0]

    all_train: list[str] = []
    all_val: list[str] = []
    fold0_val: list[str] = []
    for fold in range(10):
        path = base / f"dataset_fold{fold}.json"
        if not path.is_file():
            print(f"fold {fold}: missing")
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        train = images(payload.get("training"))
        val = images(payload.get("validation"))
        print(f"fold {fold}: train={len(train):4d} val={len(val):4d} keys={list(payload)}")
        all_train += train
        all_val += val
        if fold == 0:
            fold0_val = val

    train_unique = sorted(set(all_train))
    val_unique = sorted(set(all_val))
    everything = sorted(set(all_train) | set(all_val))

    print()
    print(f"unique across folds : {len(everything)}")
    print(f"ever in training    : {len(train_unique)}")
    print(f"ever in validation  : {len(val_unique)}")
    print(f"fold0 validation    : {len(fold0_val)}  <- subset0")

    outside = [uid for uid in train_unique if uid not in set(fold0_val)]
    print(f"training and not in fold0 validation: {len(outside)}")

    subset_path = base / "dataset_fold0_subset.json"
    if subset_path.is_file():
        payload = json.loads(subset_path.read_text(encoding="utf-8"))
        print(
            f"fold0_subset.json: train={len(images(payload.get('training')))} "
            f"val={len(images(payload.get('validation')))}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
