"""Probe which data sources are actually reachable from the instance (step 03, item 0).

This is deliberately a probe and not a downloader: `STEPS.md` step 03 says to find the
current official download method on each source page rather than guessing URLs, so the
first thing to establish is whether the box can reach them at all, and what the sources
answer with.

    .venv/bin/python scripts/probe_sources.py
"""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass

USER_AGENT = "lungscope/0.1 (+step03 probe)"


@dataclass(frozen=True)
class Probe:
    name: str
    url: str
    #: HTTP statuses that count as "reachable"; 401/403 prove reachability, not failure.
    ok: tuple[int, ...] = (200, 206, 301, 302)


PROBES = (
    Probe("monai-zoo-api", "https://api.github.com/repos/Project-MONAI/model-zoo/contents/models"),
    Probe("idc-api", "https://api.imaging.datacommons.cancer.gov/v1/collections"),
    Probe("idc-index-pypi", "https://pypi.org/pypi/idc-index/json"),
    Probe("tcia-lidc", "https://www.cancerimagingarchive.net/collection/lidc-idri/"),
    Probe("luna16-site", "https://luna16.grand-challenge.org/Data/"),
    Probe("zenodo-api", "https://zenodo.org/api/records/3723295"),
)


def head(url: str) -> tuple[int, str]:
    request = urllib.request.Request(url, method="GET", headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=45) as response:  # noqa: S310 - fixed URLs
            return response.status, response.headers.get("content-type", "")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.headers.get("content-type", "") if exc.headers else ""
    except urllib.error.URLError as exc:
        return -1, f"URLError: {exc.reason}"
    except TimeoutError:
        return -2, "timeout"


def main() -> int:
    results = []
    for probe in PROBES:
        status, ctype = head(probe.url)
        reachable = status in probe.ok
        results.append(
            {"name": probe.name, "url": probe.url, "status": status, "content_type": ctype,
             "reachable": reachable}
        )
        flag = "OK " if reachable else "NO "
        print(f"{flag} {probe.name:<16} {status:>5}  {ctype[:50]:<50} {probe.url}")

    print()
    print(json.dumps(results, indent=2))
    return 0 if all(r["reachable"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
