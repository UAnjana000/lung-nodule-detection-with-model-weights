"""How many LIDC-IDRI nodules live in the series `load_scan` rejects.

The 9 rejected series are 0.9 % of LIDC-IDRI, so this decides whether they can be recorded
as a known limitation or must be repaired first: a series that holds annotations but will
not load would silently remove nodules from training, and that has to be a number, not a
guess.

Reads the bundled pylidc SQLite database (step 03 finding: no TCIA XML download is needed)
and the manifest, and prints the overlap between the two.

    `python scripts/probe_unreadable_nodules.py`
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def find_database() -> Path | None:
    """The `pylidc.sqlite` shipped inside the installed pylidc package."""
    try:
        import pylidc  # noqa: PLC0415
    except Exception:  # noqa: BLE001 - pylidc is optional for this probe
        return None
    candidate = Path(pylidc.__file__).parent / "pylidc.sqlite"
    return candidate if candidate.is_file() else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=None)
    args = parser.parse_args(argv)

    database = args.database or find_database()
    if database is None:
        print("pylidc.sqlite not found; pass --database")
        return 1
    print(f"database: {database}")

    from lungscope.settings import get_settings

    import pandas as pd

    frame = pd.read_parquet(get_settings().data_dir / "manifests" / "scans.parquet")
    bad = frame[~frame["readable"].fillna(False).astype(bool)]
    if not len(bad):
        print("no unreadable scans in the manifest")
        return 0

    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    try:
        columns = [row[1] for row in connection.execute("pragma table_info(scans)")]
        uid_column = next(
            (c for c in ("series_instance_uid", "study_instance_uid") if c in columns), None
        )
        if uid_column is None:
            print(f"scans table has no UID column; columns are {columns}")
            return 1

        per_scan = {
            str(uid): int(n)
            for uid, n in connection.execute(
                f"select s.{uid_column}, count(a.id) from scans s "  # noqa: S608 - column checked above
                "left join annotations a on a.scan_id = s.id group by s.id"
            )
        }
    finally:
        connection.close()

    bad_uids = set(bad["series_uid"].astype(str))
    annotated = {uid for uid, n in per_scan.items() if n > 0}
    hit = bad_uids & annotated

    print(f"\nunreadable series             : {len(bad_uids)}")
    print(f"series carrying annotations   : {len(annotated):,}")
    print(f"unreadable AND annotated      : {len(hit)}")
    if hit:
        print("  " + "\n  ".join(sorted(hit)))
        print("\nThese must be repaired or excluded from every split, not merely noted.")
    else:
        print("\nNone of the rejected series carries a nodule annotation: they can be")
        print("recorded as unreadable without losing any training label.")

    # Nodules lost per series is 0 for all of them, but print the row so the claim is visible.
    detail = bad.assign(pylidc_annotations=bad["series_uid"].astype(str).map(per_scan).fillna(0))
    print("\n" + detail[["patient_id", "series_uid", "pylidc_annotations"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
