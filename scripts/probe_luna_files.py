"""List every file in the two LUNA16 Zenodo records (step 03).

The downloader has to know the exact file names and sizes before it can verify a resume,
so this prints the record contents rather than assuming them.

On the instance: `.venv/bin/python scripts/probe_luna_files.py`
"""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request

UA = {"User-Agent": "lungscope/0.1 (+step03 luna files)"}
RECORDS = (3723295, 4121926)


def main() -> int:
    for record in RECORDS:
        url = f"https://zenodo.org/api/records/{record}"
        request = urllib.request.Request(url, headers=UA)
        try:
            with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310
                payload = json.loads(response.read())
        except (urllib.error.HTTPError, urllib.error.URLError) as exc:
            print(f"record {record}: {exc}")
            continue

        title = payload.get("metadata", {}).get("title", "")
        print(f"== record {record}: {title} ==")
        for entry in payload.get("files", []):
            size_mb = entry.get("size", 0) / 2**20
            checksum = entry.get("checksum", "")
            link = entry.get("links", {}).get("self", "")
            print(f"  {entry.get('key'):<34} {size_mb:9.1f} MB  {checksum}")
            print(f"    {link}")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
