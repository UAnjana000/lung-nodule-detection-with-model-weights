"""Print the exact bundle weight and LUNA16 data-split URLs (step 03).

The README truncates in a terminal; this prints the full lines plus `large_files.yml`, which
is where the bundle records its weight file.

On the instance: `.venv/bin/python scripts/probe_bundle_urls.py`
"""

from __future__ import annotations

import re
import sys
import urllib.error
import urllib.request

UA = {"User-Agent": "lungscope/0.1 (+step03 bundle urls)"}
BASE = "https://raw.githubusercontent.com/Project-MONAI/model-zoo/dev/models/lung_nodule_ct_detection"


def fetch(url: str) -> str:
    request = urllib.request.Request(url, headers=UA)
    try:
        with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310
            return response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        return f"__HTTP_{exc.code}__"
    except urllib.error.URLError as exc:
        return f"__URLERR_{exc.reason}__"


def main() -> int:
    print("== large_files.yml ==")
    print(fetch(f"{BASE}/large_files.yml"))

    print("== every URL in docs/README.md ==")
    readme = fetch(f"{BASE}/docs/README.md")
    urls = sorted(set(re.findall(r"https?://[^\s)\]\"'<>]+", readme)))
    for url in urls:
        print(f"  {url}")

    print()
    print("== lines mentioning datasplit / split json / model.pt ==")
    for line in readme.splitlines():
        low = line.lower()
        if "datasplit" in low or "split" in low and "json" in low or "model.pt" in low:
            print(f"  {line.strip()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
