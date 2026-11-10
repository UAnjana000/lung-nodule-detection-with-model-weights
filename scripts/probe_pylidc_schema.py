"""Print the schema and a couple of rows of the bundled `pylidc.sqlite` (step 03/04 probe).

The database ships inside the pylidc package. Its table names and column names decide how
step 04 reads annotations, so they are read from the file rather than assumed.

    `python scripts/probe_pylidc_schema.py`
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=None)
    args = parser.parse_args(argv)

    database = args.database
    if database is None:
        import pylidc  # noqa: PLC0415

        database = Path(pylidc.__file__).parent / "pylidc.sqlite"
    print(f"database: {database} ({database.stat().st_size / 2**20:.1f} MB)")

    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    try:
        tables = [
            row[0]
            for row in connection.execute(
                "select name from sqlite_master where type='table' order by name"
            )
        ]
        print(f"tables ({len(tables)}): {tables}\n")
        for table in tables:
            count = connection.execute(f'select count(*) from "{table}"').fetchone()[0]  # noqa: S608
            columns = [
                (row[1], row[2])
                for row in connection.execute(f'pragma table_info("{table}")')  # noqa: S608
            ]
            print(f"{table}  rows={count:,}")
            for name, kind in columns:
                print(f"    {name:<28} {kind}")
            row = connection.execute(f'select * from "{table}" limit 1').fetchone()
            if row is not None:
                preview = str(row)
                print(f"    sample: {preview[:260]}")
            print()
    finally:
        connection.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
