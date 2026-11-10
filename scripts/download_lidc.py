"""Download the LIDC-IDRI CT series from Imaging Data Commons (step 03).

`JARVIS.md` says to use `idc-index` against the public buckets, which needs no login. The
installed version is 0.13.x, whose API differs from what `JARVIS.md` was written against:
`get_index()` is gone and the counts come from `sql_query()`.

Layout is the one pylidc expects, so a later step can point ``~/.pylidcrc`` at it::

    <data>/raw/lidc_idri/LIDC-IDRI-0001/<study_uid>/<series_uid>/*.dcm

Resumability comes from the downloader itself: it skips any series directory that already
holds at least as many ``.dcm`` files as IDC reports instances for that series.

    `python scripts/download_lidc.py --limit 5`      # the tiny set
    `python scripts/download_lidc.py`                # all 1,018
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from lungscope.settings import get_settings

COLLECTION = "lidc_idri"


def _series_frame():
    """The CT series rows for LIDC-IDRI, newest IDC index, original series only."""
    from idc_index import IDCClient  # noqa: PLC0415

    client = IDCClient()
    query = f"""
        SELECT PatientID, StudyInstanceUID, SeriesInstanceUID, instanceCount,
               ROUND(series_size_MB, 2) AS size_mb
        FROM index
        WHERE collection_id = '{COLLECTION}'
          AND Modality = 'CT'
          AND analysis_result_id IS NULL
        ORDER BY PatientID, SeriesInstanceUID
    """
    return client, client.sql_query(query)


def _count_dcm(folder: Path) -> int:
    if not folder.is_dir():
        return 0
    return sum(1 for p in folder.rglob("*") if p.is_file() and p.suffix.lower() == ".dcm")


def download(limit: int | None, root: Path, manifest: Path | None) -> int:
    client, frame = _series_frame()
    print(f"IDC data version: {client.get_idc_version()}")
    print(f"CT series available: {len(frame):,}")

    if limit:
        frame = frame.head(limit)
        print(f"limiting to the first {len(frame)} series")

    root.mkdir(parents=True, exist_ok=True)
    started = time.time()
    done = skipped = failed = 0
    failures: list[dict] = []

    for position, row in enumerate(frame.itertuples(index=False), start=1):
        patient = row.PatientID
        study = row.StudyInstanceUID
        series = row.SeriesInstanceUID
        target = root / patient / study / series
        expected = int(row.instanceCount or 0)

        have = _count_dcm(target)
        if expected and have >= expected:
            skipped += 1
            continue

        try:
            client.download_dicom_series(
                seriesInstanceUID=[series],
                downloadDir=str(root),
                dirTemplate=f"%PatientID/%StudyInstanceUID/%SeriesInstanceUID",
                quiet=True,
                show_progress_bar=False,
            )
        except Exception as exc:  # noqa: BLE001 - one bad series must not end the run
            failed += 1
            failures.append({"series_uid": series, "patient_id": patient, "error": str(exc)})
            print(f"[{position}/{len(frame)}] FAIL {patient} {series}: {exc}", flush=True)
            continue

        done += 1
        got = _count_dcm(target)
        elapsed = time.time() - started
        rate = (done + skipped) / elapsed * 60 if elapsed else 0.0
        print(
            f"[{position}/{len(frame)}] {patient} {series} slices={got}/{expected} "
            f"({rate:.1f} series/min)",
            flush=True,
        )

    summary = {
        "collection": COLLECTION,
        "requested": len(frame),
        "downloaded": done,
        "already_present": skipped,
        "failed": failed,
        "failures": failures,
        "root": str(root),
        "seconds": round(time.time() - started, 1),
    }
    print(json.dumps(summary, indent=2))
    if manifest:
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None, help="first N series only")
    parser.add_argument("--root", type=Path, default=None, help="override the target folder")
    parser.add_argument("--summary", type=Path, default=None, help="write a JSON summary here")
    args = parser.parse_args(argv)

    settings = get_settings()
    root = args.root or (settings.raw_dir / "lidc_idri")
    print(f"target: {root}")
    return download(args.limit, root, args.summary)


if __name__ == "__main__":
    sys.exit(main())
