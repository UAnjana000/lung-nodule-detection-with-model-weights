"""Locate and fetch the LIDC-IDRI XML annotations (step 03).

`JARVIS.md` says the XML annotations come from the XML-only archive linked from the TCIA
LIDC-IDRI page, and that pylidc also ships a copy. Before writing a downloader this finds out
which of those is actually reachable and what the files look like, because the TCIA wiki page
that used to host the archive predates the current site.

Prints findings only; the downloader is written against what this reports.

On the instance: `.venv/bin/python scripts/probe_lidc_xml.py`
"""

from __future__ import annotations

import io
import json
import sys
import urllib.error
import urllib.request
import zipfile

UA = {"User-Agent": "lungscope/0.1 (+step03 lidc xml)"}

# Candidate hosts, in the order the documents name them.
CANDIDATES = (
    ("tcia-api-series", "https://services.cancerimagingarchive.net/nbia-api/services/v1/getSeries?Collection=LIDC-IDRI&Modality=CT"),
    ("tcia-collection-page", "https://www.cancerimagingarchive.net/collection/lidc-idri/"),
    ("idc-v3-collection", "https://api.imaging.datacommons.cancer.gov/v3/collections/lidc_idri"),
)


def get(url: str, timeout: int = 60) -> tuple[int, bytes]:
    request = urllib.request.Request(url, headers=UA)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, b""
    except urllib.error.URLError as exc:
        return -1, str(exc.reason).encode()


def main() -> int:
    for name, url in CANDIDATES:
        status, body = get(url)
        print(f"{name:<22} {status:>4}  {len(body):>9} bytes  {url}")

    print()
    print("== pylidc's bundled annotations ==")
    try:
        import pylidc  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001
        print(f"pylidc import failed: {type(exc).__name__}: {exc}")
    else:
        print(f"pylidc file: {pylidc.__file__}")
        import pathlib

        root = pathlib.Path(pylidc.__file__).parent
        for path in sorted(root.rglob("*"))[:40]:
            if path.is_file():
                print(f"  {path.relative_to(root)}  {path.stat().st_size} bytes")

    print()
    print("== is there a pyLIDC sqlite/dicom cache? ==")
    import pathlib

    home = pathlib.Path.home()
    for candidate in (home / ".pylidc", home / ".pylidcrc", home / "pylidc.sqlite"):
        print(f"  {candidate}: exists={candidate.exists()}")

    print()
    print("== does the IDC v3 collection mention annotations? ==")
    status, body = get("https://api.imaging.datacommons.cancer.gov/v3/collections/lidc_idri")
    if body:
        try:
            payload = json.loads(body)
            print(f"  keys: {list(payload)}")
            for key in ("supporting_data", "description"):
                value = payload.get(key)
                if value:
                    print(f"  {key}: {str(value)[:400]}")
        except json.JSONDecodeError:
            print(f"  non-json: {body[:200]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
