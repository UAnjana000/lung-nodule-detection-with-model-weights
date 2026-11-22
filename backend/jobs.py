"""Single-worker inference queue and bounded DICOM archive extraction."""

from __future__ import annotations

import shutil
import stat
import threading
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PureWindowsPath


def safe_extract(zip_path, dest, max_bytes, max_files) -> None:
    destination = Path(dest).resolve()
    with zipfile.ZipFile(zip_path) as archive:
        entries = archive.infolist()
        if len(entries) > max_files or sum(entry.file_size for entry in entries) > max_bytes:
            raise ValueError("DICOM archive exceeds the extraction limit")
        targets = {}
        paths = []
        for entry in entries:
            name = entry.filename
            parts = name.rstrip("/").split("/")
            mode = stat.S_IFMT(entry.external_attr >> 16)
            if (
                not parts or "\\" in name or any(part in {"", ".", ".."} for part in parts)
                or any(":" in part or part.endswith((".", " ")) or PureWindowsPath(part).is_reserved() for part in parts)
                or mode not in (0, stat.S_IFDIR, stat.S_IFREG)
                or bool(entry.flag_bits & 1)
            ):
                raise ValueError("DICOM archive contains an unsafe path or entry")
            target = destination.joinpath(*parts)
            key = "/".join(part.casefold() for part in parts)
            if key in targets or not target.resolve().is_relative_to(destination):
                raise ValueError("DICOM archive contains duplicate or unsafe paths")
            targets[key] = entry.is_dir()
            paths.append((entry, target, key))
        for entry, _target, key in paths:
            parts = key.split("/")
            if any(targets.get("/".join(parts[:depth])) is False for depth in range(1, len(parts))):
                raise ValueError("DICOM archive places a file inside another file")
        for entry, target, _key in paths:
            if entry.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(entry) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output)


class JobQueue:
    def __init__(self, analyze):
        self._analyze = analyze
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lungscope")
        self._lock = threading.Lock()
        self._jobs = {}
        self._active = {}

    def submit(self, scan_id: str) -> str:
        with self._lock:
            if scan_id in self._active:
                return self._active[scan_id]
            job_id = uuid.uuid4().hex
            self._jobs[job_id] = {"job_id": job_id, "scan_id": scan_id, "status": "queued", "stage": "Queued"}
            self._active[scan_id] = job_id
            self._pool.submit(self._run, job_id, scan_id)
            return job_id

    def status(self, job_id: str) -> dict | None:
        with self._lock:
            record = self._jobs.get(job_id)
            return dict(record) if record is not None else None

    def _update(self, job_id, **fields):
        with self._lock:
            self._jobs[job_id].update(fields)

    def _run(self, job_id, scan_id):
        from lungscope.errors import BadGeometry, ScanReadError, UnsupportedInput

        self._update(job_id, status="running", stage="Preparing models")
        try:
            self._analyze(scan_id, lambda stage: self._update(job_id, stage=stage))
        except FileNotFoundError:
            self._update(job_id, status="failed", stage="Failed", error="A registered model weight or scan file is missing.")
        except (BadGeometry, ScanReadError, UnsupportedInput):
            self._update(job_id, status="failed", stage="Failed", error="The files could not be read as one supported chest CT.")
        except Exception as exc:
            # Reader exceptions may carry paths or DICOM metadata. Expose a fixed diagnostic.
            self._update(job_id, status="failed", stage="Failed", error=f"Analysis failed ({type(exc).__name__}).")
        else:
            self._update(job_id, status="done", stage="Done")
        finally:
            with self._lock:
                self._active.pop(scan_id, None)

    def close(self) -> None:
        self._pool.shutdown(wait=True, cancel_futures=True)
