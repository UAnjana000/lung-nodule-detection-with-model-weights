"""Download LUNA16 (step 03).

`JARVIS.md` limits this to the CSV files, the `.mhd` images of `subset0` (for the format test
and the step 03 pair check), and the lung-segmentation masks. The other eight subsets are the
same patients as LIDC-IDRI in another container, so downloading them would spend ~120 GB and
duplicate data already fetched from IDC.

URLs and MD5s were read from the Zenodo records themselves (`scripts/probe_luna_files.py`),
not guessed:

* record 3723295 "LUNA16 Part 1/2" holds the CSVs and subsets 0-6
* record 4121926 "LUNA16 Part 2/2" holds subsets 7-9

Every archive is verified against the MD5 Zenodo publishes for it before it is unpacked gross
corruption is caught at download time rather than three steps later.

Resumable: a file already on disk at full size with a matching MD5 is skipped; a partial file
continues from where it stopped because both `Range` and `Content-Length` are used.

    `python scripts/download_luna16.py --csv-only`
    `python scripts/download_luna16.py`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

from lungscope.settings import get_settings

CHUNK = 8 * 1024 * 1024
TIMEOUT = 120
UA = {"User-Agent": "lungscope/0.1 (+step03 luna16)"}

# Zenodo serves each record's files at a stable path.
URL_TEMPLATE = "https://zenodo.org/records/{record}/files/{name}?download=1"
RECORD_1 = 3723295
RECORD_2 = 4121926


@dataclass(frozen=True)
class Asset:
    """One downloadable file: where it lives, how big it is, and its published MD5."""

    name: str
    record: int
    md5: str
    size_mb: float
    unpack_to: str | None = None  # subdirectory to extract into, None = do not unpack

    @property
    def url(self) -> str:
        return URL_TEMPLATE.format(record=self.record, name=self.name)

# Sizes and MD5s copied verbatim from `scripts/probe_luna_files.py` output.
CSVS = (
    Asset("annotations.csv", RECORD_1, "f4404df491aee6445a4485061bfdffdd", 0.1),
    Asset("candidates.csv", RECORD_1, "2493fb3a766f71a7e1c6591d45191215", 52.9),
    Asset("candidates_V2.zip", RECORD_1, "2d9c19aa140e6c6705bb81ee26742022", 10.9, "candidates_v2"),
    Asset("sampleSubmission.csv", RECORD_1, "76df445fe9f4899fd1fff417d234ca14", 0.0),
    Asset("evaluationScript.zip", RECORD_1, "02680d438a80dc26eeff0c12e1942642", 20.8, "evaluation"),
    Asset("seg-lungs-LUNA16.zip", RECORD_1, "76a63198623f978f625994bf34447db8", 289.8, "seg_lungs"),
)
SUBSET0 = Asset("subset0.zip", RECORD_1, "1065b0f42b8c25cf29260fd924a3c3a2", 6496.4, "images")


def md5_of(path: Path, progress=None) -> str:
    digest = hashlib.md5()  # noqa: S324 - the checksum is the source's, not a security control
    total = path.stat().st_size
    read = 0
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK):
            digest.update(chunk)
            read += len(chunk)
            if progress:
                progress(read, total)
    return digest.hexdigest()


def download(asset: Asset, target: Path, log=print) -> Path:
    """Fetch one asset, resuming a partial file, then verify its MD5."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        log(f"  exists: {target.name} ({target.stat().st_size / 2**20:.1f} MB), verifying")
        if md5_of(target) == asset.md5:
            log(f"  verified: {target.name}")
            return target
        log(f"  checksum mismatch, re-downloading: {target.name}")
        target.unlink()

    partial = target.with_suffix(target.suffix + ".part")
    start = partial.stat().st_size if partial.exists() else 0
    headers = dict(UA)
    if start:
        headers["Range"] = f"bytes={start}-"
        log(f"  resuming {target.name} at {start / 2**20:.1f} MB")

    request = urllib.request.Request(asset.url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:  # noqa: S310
            total = int(response.headers.get("Content-Length", 0)) + start
            mode = "ab" if start else "wb"
            written = start
            started = time.time()
            with partial.open(mode) as handle:
                while chunk := response.read(CHUNK):
                    handle.write(chunk)
                    written += len(chunk)
                    if total:
                        pct = 100 * written / total
                        rate = (written - start) / max(time.time() - started, 1e-6) / 2**20
                        log(f"  {target.name}: {pct:5.1f}% ({written / 2**20:.0f} MB, {rate:.1f} MB/s)")
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"{asset.name}: HTTP {exc.code}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"{asset.name}: {exc.reason}") from exc

    partial.replace(target)
    actual = md5_of(target)
    if actual != asset.md5:
        raise RuntimeError(f"{asset.name}: md5 {actual} != published {asset.md5}")
    log(f"  verified: {target.name} ({target.stat().st_size / 2**20:.1f} MB)")
    return target


def unpack(archive: Path, destination: Path, log=print) -> int:
    """Extract a zip, rejecting traversal. Returns the number of files written.

    The archive itself often sits in the folder it extracts into, so "already done" is
    decided by files other than the archive, not by ``any(iterdir())``.
    """
    destination.mkdir(parents=True, exist_ok=True)
    present = [p for p in destination.iterdir() if p != archive and not p.name.startswith(".")]
    if present:
        log(f"  already unpacked: {destination} ({len(present)} entries)")
        return 0
    written = 0
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            name = info.filename
            if info.is_dir():
                continue
            if name.startswith("/") or ".." in Path(name).parts:
                raise RuntimeError(f"unsafe path in {archive.name}: {name}")
            out = destination / name
            out.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, out.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            written += 1
    log(f"  unpacked {written} files into {destination}")
    return written


def run(assets, root: Path, log=print) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    summary = {"root": str(root), "assets": [], "unpacked": 0, "failed": []}
    for asset in assets:
        log(f"== {asset.name} ({asset.size_mb:.1f} MB) ==")
        try:
            path = download(asset, root / asset.name, log)
        except RuntimeError as exc:
            log(f"  FAILED: {exc}")
            summary["failed"].append({"name": asset.name, "error": str(exc)})
            continue
        summary["assets"].append({"name": asset.name, "md5": asset.md5, "bytes": path.stat().st_size})
        if asset.unpack_to:
            summary["unpacked"] += unpack(path, root / asset.unpack_to, log)
    return summary


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=settings.raw_dir / "luna16")
    parser.add_argument("--csv-only", action="store_true", help="skip subset0 and the masks")
    parser.add_argument("--summary", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.csv_only:
        assets = CSVS
    else:
        assets = (*CSVS, SUBSET0)

    print(f"target: {args.root}")
    summary = run(assets, args.root)
    print(json.dumps(summary, indent=2))
    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
