"""List the MONAI lung-nodule-detection bundle contents (step 03).

The README URL guessed in the first pass 404'd, so this walks the repository tree through
the GitHub API instead: the bundle's config files (needed by the gate), its weight file,
and any data-split lists the bundle ships. Nothing is downloaded but the tree listing.

Run on the instance: `.venv/bin/python scripts/probe_bundle.py`
"""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request

API = "https://api.github.com/repos/Project-MONAI"
TREE = "https://api.github.com/repos/Project-MONAI/tutorials/git/trees/main?recursive=1"
CONTENTS = "https://api.github.com/repos/Project-MONAI/model-zoo/contents/models/lung_nodule_ct_detection"
RAW = ("https://raw.githubusercontent.com/Project-MONAI/model-zoo/dev/"
       "models/lung_nodule_ct_detection/docs/README.md")
UA = {"User-Agent": "lungscope/0.1 (+step03 bundle probe)"}


def get_json(url: str) -> tuple[int, object]:
    request = urllib.request.Request(url, headers=UA)
    try:
        with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, None
    except (urllib.error.URLError, json.JSONDecodeError):
        return -1, None


def walk(url: str, prefix: str = "") -> None:
    status, payload = get_json(url)
    if status != 200 or not isinstance(payload, list):
        print(f"  listing failed at {prefix or '/'}: status {status}")
        return
    for entry in payload:
        name = entry.get("name", "")
        kind = entry.get("type")
        size = entry.get("size")
        if entry.get("type") == "dir":
            walk(entry["url"], f"{prefix}/{entry.get('name')}")
        elif kind == "file":
            print(f"  {prefix}/{name:<46} {size:>10} bytes")
        elif kind == "symlink":
            print(f"  {prefix}/{name:<46} (symlink)")


def main() -> int:
    print("== model-zoo/models/lung_nodule_ct_detection (recursive) ==")
    walk(CONTENTS)

    print()
    print("== README candidates ==")
    for candidate in (
        RAW,
        "https://raw.githubusercontent.com/Project-MONAI/model-zoo/dev/"
        "models/lung_nodule_ct_detection/README.md",
        "https://raw.githubusercontent.com/Project-MONAI/model-zoo/main/"
        "models/lung_nodule_ct_detection/README.md",
    ):
        request = urllib.request.Request(candidate, headers=UA)
        try:
            with urllib.request.urlopen(request, timeout=45) as response:  # noqa: S310
                body = response.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as exc:
            print(f"  {exc.code} {candidate}")
            continue
        except urllib.error.URLError as exc:
            print(f"  ERR {candidate}: {exc.reason}")
            continue
        print(f"  200 {candidate} ({len(body)} bytes)")
        for line in body.splitlines():
            low = line.lower()
            if any(k in low for k in (".json", ".pt", "download", "subset", "split", "wget", "curl")):
                print(f"    {line.strip()[:140]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
