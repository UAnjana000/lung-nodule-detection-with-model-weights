"""Inspect the LUNA16 ten-fold split JSON structure (step 03).

The bundle's split files are not in the shape the downloader first assumed: it found 0 series
in `dataset_fold0.json`. This prints the real keys and a sample entry so the parser is
written against the actual file instead of a guess.

On the instance: `.venv/bin/python scripts/probe_splits.py`
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from lungscope.settings import get_settings


def main() -> int:
    root = get_settings().data_dir / "raw" / "luna16" / "splits"
    print(f"split root: {root}")

    files = sorted(root.rglob("dataset_fold*.json"))
    print(f"fold files ({len(files)}):")
    for f in files:
        print(f"  {f.relative_to(root)}  {f.stat().st_size} bytes")

    if not files:
        print("no fold files found")
        for p in sorted(root.rglob("*"))[:40]:
            print(f"  {p.relative_to(root)}")
        return 1

    first = files[0]
    payload = json.loads(first.read_text(encoding="utf-8"))
    print()
    print(f"== {first.name} ==")
    print(f"type : {type(payload).__name__}")
    if isinstance(payload, dict):
        for key, value in payload.items():
            kind = type(value).__name__
            size = len(value) if hasattr(value, "__len__") else "-"
            sample = ""
            if isinstance(value, list) and value:
                sample = repr(value[0])[:100]
            elif isinstance(value, dict) and value:
                sample = repr(next(iter(value.items())))[:100]
            print(f"  {key:<16} {kind:<6} len={size}  sample={sample}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
