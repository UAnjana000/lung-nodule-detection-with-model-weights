"""Check whether pylidc's bundled SQLite database already holds the LIDC annotations.

`JARVIS.md` says to download the XML-only archive from TCIA, but pylidc ships a 26 MB
`pylidc.sqlite` that may contain the same annotations. If it does, step 03 needs no extra
download and step 04 can read the database instead of parsing XML. This measures what is in
the file rather than assuming either way.

On the instance: `.venv/bin/python scripts/probe_pylidc_db.py`
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path


def main() -> int:
    import pylidc  # noqa: PLC0415

    db = Path(pylidc.__file__).parent / "pylidc.sqlite"
    print(f"database: {db} ({db.stat().st_size / 2**20:.1f} MB)")

    connection = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        tables = [
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
            )
        ]
        print(f"tables ({len(tables)}): {tables}")

        for table in tables:
            count = connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]  # noqa: S608
            columns = [
                row[1] for row in connection.execute(f"PRAGMA table_info({table})")  # noqa: S608
            ]
            print(f"  {table:<24} rows={count:>7,}  cols={columns}")

        # A couple of real rows, to confirm this is annotation data and not an empty schema.
        for table in tables:
            rows = connection.execute(f"SELECT * FROM {table} LIMIT 2").fetchall()  # noqa: S608
            if rows:
                print()
                print(f"sample from {table}:")
                for row in rows:
                    print(f"  {str(row)[:300]}")
    finally:
        connection.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
