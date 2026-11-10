"""Re-run `load_scan` on the series the manifest recorded as unreadable.

After a reader change this says, per series, whether it now loads and what the loader had to
do to it. The manifest's own verdict is printed alongside, so a change that fixes some series
and not others is visible instead of averaged away.

    `python scripts/recheck_unreadable.py`
    `python scripts/recheck_unreadable.py <series_uid> ...`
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series", nargs="*")
    args = parser.parse_args(argv)

    import pandas as pd

    from lungscope.io.load import load_scan
    from lungscope.settings import get_settings

    data_dir = get_settings().data_dir
    frame = pd.read_parquet(data_dir / "manifests" / "scans.parquet")
    bad = frame[~frame["readable"].fillna(False).astype(bool)]

    targets = list(args.series) or bad["series_uid"].astype(str).tolist()
    paths = dict(zip(frame["series_uid"].astype(str), frame["path"], strict=False))
    previous = dict(zip(bad["series_uid"].astype(str), bad["error"], strict=False))

    fixed = still = 0
    for uid in targets:
        row_path = paths.get(uid)
        if row_path is None:
            print(f"{uid}: not in the manifest")
            continue
        print(f"\n=== {uid}")
        print(f"  manifest said: {previous.get(uid, '(readable)')}")
        try:
            scan = load_scan(Path(row_path))
        except Exception as exc:  # noqa: BLE001 - the failure is the result
            print(f"  load_scan: FAILED  {type(exc).__name__}: {exc}")
            still += 1
            continue
        repair = scan.meta.get("repair", "")
        print(f"  load_scan: OK  shape={scan.array.shape}  spacing={scan.spacing_xyz}")
        print(f"  repair   : {repair or '(none needed)'}")
        fixed += 1

    print(f"\nnow readable {fixed}, still rejected {still}, of {len(targets)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
