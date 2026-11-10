"""Inspect the installed `idc-index` and the IDC v3 API (step 03).

Both drifted from what `JARVIS.md` was written against: the v1 API is 410 Gone and the v2
API now answers 410 with "replaced by the IDC v3 API", and `IDCClient` no longer has
`get_index`. This prints what the installed version actually offers so the downloader is
written against reality.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request

UA = {"User-Agent": "lungscope/0.1 (+step03 idc probe)"}
V3 = "https://api.imaging.datacommons.cancer.gov/v3"


def get(url: str) -> tuple[int, object]:
    request = urllib.request.Request(url, headers=UA)
    try:
        with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310
            raw = response.read()
            return response.status, _maybe_json(raw)
    except urllib.error.HTTPError as exc:
        return exc.code, _maybe_json(exc.read())
    except urllib.error.URLError as exc:
        return -1, f"URLError: {exc.reason}"


def _maybe_json(raw: bytes) -> object:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw[:300].decode("utf-8", "replace")


def main() -> int:
    print("== IDC v3 API ==")
    for path in ("/collections", "/collections/lidc_idri"):
        status, payload = get(V3 + path)
        size = len(json.dumps(payload)) if isinstance(payload, (dict, list)) else len(str(payload))
        print(f"GET {V3 + path} -> {status} ({size} bytes)")
        if isinstance(payload, dict):
            print(f"  keys: {list(payload)[:10]}")
        elif isinstance(payload, str):
            print(f"  {payload[:200]}")

    print()
    print("== IDCClient surface ==")

    import idc_index  # noqa: PLC0415

    print(f"idc_index file: {idc_index.__file__}")
    try:
        from importlib.metadata import version  # noqa: PLC0415

        print(f"idc-index version: {version('idc-index')}")
    except Exception:  # noqa: BLE001
        pass

    from idc_index import IDCClient  # noqa: PLC0415

    public = sorted(n for n in dir(IDCClient) if not n.startswith("_"))
    print(f"IDCClient public members ({len(public)}): {public}")

    client = IDCClient()
    for name in public:
        if "index" in name.lower() or "sql" in name.lower() or "query" in name.lower():
            print(f"  candidate: {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
