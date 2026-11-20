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
import inspect
import json
import os
import sys
import threading
import time
from pathlib import Path

from lungscope.settings import get_settings

COLLECTION = "lidc_idri"
DIR_TEMPLATE = "%PatientID/%StudyInstanceUID/%SeriesInstanceUID"
HEARTBEAT_SECONDS = 30.0


def _preferred_sources() -> tuple[str, ...]:
    """Inside Google Colab (/content), pull from IDC's GCS mirror first, falling back to AWS."""
    override = os.environ.get("LUNGSCOPE_IDC_SOURCE", "").strip().lower()
    if override in ("gcs", "aws"):
        return (override,)
    if Path("/content").is_dir():
        return ("gcs", "aws")
    return ("aws",)


def _download_series_batch(client, series_uids: list[str], root: Path, source: str) -> None:
    kwargs: dict = {
        "seriesInstanceUID": series_uids,
        "downloadDir": str(root),
        "dirTemplate": DIR_TEMPLATE,
        "quiet": True,
        "show_progress_bar": False,
    }
    try:
        params = inspect.signature(client.download_dicom_series).parameters
    except (TypeError, ValueError):
        params = {}
    if "source_bucket_location" in params:
        kwargs["source_bucket_location"] = source
    client.download_dicom_series(**kwargs)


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
    total = 0
    for _, _, filenames in os.walk(folder):
        for name in filenames:
            if name.lower().endswith(".dcm"):
                total += 1
    return total


def _is_complete(got: int, expected: int) -> bool:
    return got >= expected if expected > 0 else got > 0


def _run_with_heartbeat(targets: list[Path], started: float, fn) -> None:
    stop_event = threading.Event()

    def _beat() -> None:
        while not stop_event.wait(HEARTBEAT_SECONDS):
            present_dirs = sum(1 for t in targets if t.is_dir())
            elapsed = time.time() - started
            print(
                f"  [heartbeat {elapsed:6.0f}s] {present_dirs:,}/{len(targets):,} "
                f"series folders materialized...",
                flush=True,
            )

    worker = threading.Thread(target=_beat, name="lidc-heartbeat", daemon=True)
    worker.start()
    try:
        fn()
    finally:
        stop_event.set()
        worker.join(timeout=1.0)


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
    pending: list[tuple[int, str, str, str, Path, int, float]] = []

    for position, row in enumerate(frame.itertuples(index=False), start=1):
        patient = str(row.PatientID)
        study = str(row.StudyInstanceUID)
        series = str(row.SeriesInstanceUID)
        target = root / patient / study / series
        expected = int(row.instanceCount or 0)
        size_mb = float(getattr(row, "size_mb", 0.0) or 0.0)

        have = _count_dcm(target)
        if expected and have >= expected:
            skipped += 1
            continue
        pending.append((position, patient, study, series, target, expected, size_mb))

    if pending:
        sources = _preferred_sources()
        pending_uids = [item[3] for item in pending]
        pending_targets = [item[4] for item in pending]
        pending_gb = sum(item[6] for item in pending) / 1024.0
        bulk_error: str | None = None

        for source in sources:
            still_missing = [
                item[3]
                for item in pending
                if not _is_complete(_count_dcm(item[4]), item[5])
            ]
            if not still_missing:
                break
            print(
                f"downloading {len(still_missing):,} series (~{pending_gb:.1f} GB; "
                f"{skipped:,} already complete) in a single bulk s5cmd batch "
                f"(source={source})...",
                flush=True,
            )
            try:
                _run_with_heartbeat(
                    pending_targets,
                    started,
                    lambda uids=still_missing, src=source: _download_series_batch(
                        client, uids, root, src
                    ),
                )
                bulk_error = None
                break
            except Exception as exc:  # noqa: BLE001 - try fallback mirror, then per-series retry
                bulk_error = str(exc)
                print(
                    f"bulk pass from {source} reported an error ({exc}); "
                    "checking remaining series...",
                    flush=True,
                )

        retry_source = sources[-1]
        total_slices = 0
        for position, patient, study, series, target, expected, _ in pending:
            got = _count_dcm(target)
            if _is_complete(got, expected):
                done += 1
                total_slices += got
                continue

            retry_error: str | None = None
            try:
                _download_series_batch(client, [series], root, retry_source)
            except Exception as exc:  # noqa: BLE001 - one bad series must not end the run
                retry_error = str(exc)

            got = _count_dcm(target)
            if retry_error is None and _is_complete(got, expected):
                done += 1
                total_slices += got
                print(
                    f"[{position}/{len(frame)}] RECOVERED {patient} {series} "
                    f"slices={got}/{expected}",
                    flush=True,
                )
            else:
                failed += 1
                reason = (
                    retry_error
                    or bulk_error
                    or f"incomplete slice count: got {got}, expected {expected}"
                )
                failures.append(
                    {"series_uid": series, "patient_id": patient, "error": reason}
                )
                print(
                    f"[{position}/{len(frame)}] FAIL {patient} {series} "
                    f"slices={got}/{expected}: {reason}",
                    flush=True,
                )

        elapsed = time.time() - started
        rate = (done + skipped) / elapsed * 60 if elapsed else 0.0
        print(
            f"verified {done:,} downloaded + {skipped:,} cached series "
            f"({total_slices:,} new slices) in {elapsed:.1f}s ({rate:.1f} series/min)",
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
