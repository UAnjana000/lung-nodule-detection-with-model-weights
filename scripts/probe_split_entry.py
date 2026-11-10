"""Print one raw entry from each fold-0 split list (step 03).

The `bundle_train_series.txt` writer produced an empty file, so the exact shape of an entry is
printed raw. Reading it is what decides the fix, rather than another guess.

On the instance: `.venv/bin/python scripts/probe_split_entry.py`
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from lungscope.settings import get_settings


def main() -> int:
    root = get_settings().data_dir / "raw" / "luna16" / "splits"
    candidates = sorted(root.rglob("mhd_original/dataset_fold0.json"))
    if not candidates:
        print("no mhd_original/dataset_fold0.json")
        return 1

    path = candidates[0]
    print(f"file: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    print(f"keys: {list(payload)}")

    for key in payload:
        entries = payload[key]
        print()
        print(f"== {key} ({len(entries)} entries) ==")
        print(f"  first entry type: {type(entries[0]).__name__}")
        print(f"  first entry raw : {json.dumps(entries[0])[:400]}")

    # The full set of stem ids on both sides, to show why the filter emptied the list.
    def ids(entries):
        out = []
        for entry in entries:
            if isinstance(entry, str):
                out.append(entry)
            elif isinstance(entry, dict) and isinstance(entry.get("image"), str):
                out.append(entry["image"])
        return out

    train = ids(payload.get("training"))
    val = ids(payload.get("validation"))
    print()
    print(f"training ids: {len(train)}; validation ids: {len(val)}")
    print(f"sample train: {train[0] if train else '-'}")
    print(f"sample val  : {val[0] if val else '-'}")

    def stem(x: str) -> str:
        return Path(x).name.rsplit(".", 1)[0]

    train_stems = {stem(x) for x in train}
    val_stems = {stem(x) for x in val}
    print(f"unique train stems: {len(train_stems)}; unique val stems: {len(val_stems)}")
    print(f"train stems not in fold0 val: {len(train_stems - val_stems)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
