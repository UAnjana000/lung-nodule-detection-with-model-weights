"""Print the exact signatures of the idc_index methods the downloader uses.

Guessing call signatures cost time on the count probe, so the downloader's two calls are
verified here before a 125 GB job starts.

On the instance: `.venv/bin/python scripts/probe_idc_signatures.py`
"""

from __future__ import annotations

import inspect
import sys


def main() -> int:
    from idc_index import IDCClient  # noqa: PLC0415

    for name in (
        "download_dicom_series",
        "download_from_selection",
        "download_collection",
        "download_dicom_studies",
        "download_dicom_patients",
        "sql_query",
        "get_series_size",
        "get_series_file_URLs",
    ):
        method = getattr(IDCClient, name, None)
        if method is None:
            print(f"{name}: MISSING")
            continue
        print(f"{name}{inspect.signature(method)}")
        doc = (inspect.getdoc(method) or "").splitlines()
        for line in doc[:12]:
            print(f"    {line}")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
