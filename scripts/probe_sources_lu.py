"""Discover the real download URLs for LUNA16 and the MONAI bundle (step 03).

`STEPS.md` step 03.1 says to find the current official download method on each source
page and not to guess URLs, so this reads the pages and prints what they actually link to.
It downloads nothing.

On the instance: `.venv/bin/python scripts/discover_sources.py`
"""

from __future__ import annotations

import json
import re
import sys
import urllib.error
import urllib.request
from html.parser import HTMLParser

UA = {"User-Agent": "lungscope/0.1 (+step03 discovery)"}

LUNA_PAGE = "https://luna16.grand-challenge.org/Data/"
ZENODO_SEARCH = "https://zenodo.org/api/records?q=luna16&size=20"
MONAI_README = (
    "https://raw.githubusercontent.com/Project-MONAI/model-zoo/dev/"
    "models/lung_nodule_ct_detection/README.md"
)
MONAI_CFG_DIR = (
    "https://api.github.com/repos/Project-MONAI/model-zoo/contents/"
    "models/lung_nodule_ct_detection/configs"
)


class LinkParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[tuple[str, str]] = []
        self._href: str | None = None
        self._text: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag == "a":
            self._href = dict(attrs).get("href")
            self._text = []

    def handle_data(self, data: str) -> None:
        if self._href is not None:
            self._text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._href is not None:
            self.links.append((self._href, " ".join("".join(self._text).split())))
            self._href = None


def fetch(url: str, timeout: int = 60) -> tuple[int, bytes]:
    request = urllib.request.Request(url, headers=UA)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, b""
    except urllib.error.URLError as exc:
        return -1, str(exc.reason).encode()


def show_luna_page() -> None:
    print("== LUNA16 Data page ==")
    status, body = fetch(LUNA_PAGE)
    print(f"status {status}, {len(body)} bytes")
    if not body:
        return
    parser = LinkParser()
    parser.feed(body.decode("utf-8", "replace"))
    interesting = [
        (href, text)
        for href, text in parser.links
        if any(k in (href + text).lower() for k in ("zenodo", "download", "subset", "csv", "csv"))
    ]
    for href, text in interesting[:40]:
        print(f"  {text[:40]:<40} {href}")


def show_zenodo() -> None:
    print()
    print("== Zenodo records matching 'luna16' ==")
    status, body = fetch(ZENODO_SEARCH)
    print(f"status {status}, {len(body)} bytes")
    if not body:
        return
    payload = json.loads(body)
    for hit in payload.get("hits", {}).get("hits", [])[:12]:
        title = hit.get("metadata", {}).get("title", "")[:70]
        files = hit.get("files", [])
        total = sum(f.get("size", 0) for f in files) / 2**30
        print(f"  id={hit.get('id')}  files={len(files):<3} {total:6.2f} GB  {title}")
        for f in files[:3]:
            print(f"      {f.get('key')}  {f.get('size', 0) / 2**20:.1f} MB")
            print(f"      {f.get('links', {}).get('self', '')}")


def show_monai() -> None:
    print()
    print("== MONAI bundle: configs dir ==")
    status, body = fetch(MONAI_CFG_DIR)
    print(f"status {status}")
    if body:
        try:
            entries = json.loads(body)
            for entry in entries:
                print(f"  {entry.get('name'):<40} {entry.get('size')} bytes")
        except json.JSONDecodeError:
            print(f"  non-json: {body[:200]}")

    print()
    print("== MONAI bundle README: download-facing lines ==")
    status, body = fetch(MONAI_README)
    print(f"status {status}, {len(body)} bytes")
    if not body:
        return
    text = body.decode("utf-8", "replace")
    for line in text.splitlines():
        low = line.lower()
        if re.search(r"\.json|\.mhd|download|dataset|subset|split|wget|curl|http", low):
            print(f"  {line.strip()[:150]}")


def main() -> int:
    show_luna_page()
    show_zenodo()
    show_monai()
    return 0


if __name__ == "__main__":
    sys.exit(main())
