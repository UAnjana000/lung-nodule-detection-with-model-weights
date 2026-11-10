"""Establish the current IDC access path (step 03).

The legacy `api.imaging.datacommons.cancer.gov/v1` endpoint answers 410 Gone, so the probe
in `probe_sources.py` can only tell us that the old way is dead. This script checks the v2
API and the `idc-client` library that `JARVIS.md` names, and asks for the CT series count of
the IDLC collection so the step 3 gate numbers are known before any download starts.

Run on the instance: `.venv/bin/python scripts/probe_idc.py`
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request

V2 = "https://api.imaging.datacommons.cancer.gov/v2"
UA = {"User-Agent": "lungscope/0.1 (+step03 idc probe)"}


def get(url: str) -> tuple[int, object]:
    request = urllib.request.Request(url, headers=UA)
    try:
        with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310
            body = response.read()
            try:
                return response.status, json.loads(body)
            except json.JSONDecodeError:
                return response.status, body[:400].decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()[:400].decode("utf-8", "replace")
    except urllib.error.URLError as exc:
        return -1, f"URLError: {exc.reason}"


def main() -> int:
    for path in ("/collections", "/collections/lidc_idri"):
        status, payload = get(V2 + path)
        print(f"GET {V2 + path} -> {status}")
        if isinstance(payload, (dict, list)):
            blob = json.dumps(payload)
            print(f"  json, {len(blob)} bytes; keys={list(payload)[:8] if isinstance(payload, dict) else 'list'}")
        else:
            print(f"  {payload[:200]}")

    print()
    print("== idc-index ==")
    try:
        from idc_index import IDCClient  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001 - report whatever broke
        print(f"import failed: {type(exc).__name__}: {exc}")
        return 1
    else:
        print(f"import ok: {IDCClient.__module__}")

    client = IDCClient()
    try:
        index = client.get_index()
    except Exception as exc:  # noqa: BLE001
        print(f"get_index failed: {type(exc).__name__}: {exc}")
        return 1

    print(f"index rows: {len(index):,}")
    print(f"index columns: {list(index.columns)}")

    ct = index[(index["collection_id"] == "lidc_idri") & (index["Modality"] == "CT")]
    print(f"lidc_idri CT series: {len(ct):,}")
    print(f"lidc_idri CT patients: {ct['PatientID'].nunique():,}")
    print(f"series with instance count: {ct['instanceCount'].dtype if 'instanceCount' in ct else 'n/a'}")
    print(ct.head(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
