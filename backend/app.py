"""Local FastAPI service for upload, inference and the research dashboard."""

from __future__ import annotations

import hmac
import json
import math
import re
import shutil
import uuid
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path, PureWindowsPath

import pydicom
import torch
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response

from backend.jobs import JobQueue, safe_extract
from backend.render import PLANES, slice_png
from lungscope.explain.gradcam import TARGETS
from lungscope.pipeline.infer import MODEL_NAMES, Pipeline, Result
from lungscope.settings import get_settings

MAX_UPLOAD = 2_000_000_000
MAX_VOXELS = 150_000_000
MAX_FILES = 2560
MAX_HEADER = 16_384
SCAN_ID = re.compile(r"[0-9a-f]{32}\Z")


def _filename(upload: UploadFile) -> str:
    filename = upload.filename or ""
    if (
        not filename or "/" in filename or "\\" in filename or ":" in filename
        or filename.endswith((" ", ".")) or PureWindowsPath(filename).is_reserved()
    ):
        raise ValueError("Upload filenames must be plain filenames.")
    return filename


def _save_upload(upload: UploadFile, path: Path, limit: int) -> None:
    written = 0
    with path.open("xb") as output:
        while chunk := upload.file.read(1024 * 1024):
            written += len(chunk)
            if written > limit:
                raise ValueError("The uploaded file exceeds the size limit.")
            output.write(chunk)
    if not written:
        raise ValueError("An uploaded file is empty.")


def _validate_mhd(header: Path, payload: Path) -> None:
    fields = {}
    for line in header.read_text(encoding="ascii").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        key, separator, value = line.partition("=")
        key = key.strip().lower()
        if not separator or key in fields:
            raise ValueError("The MetaImage header has an invalid or repeated field.")
        fields[key] = value.strip()
    if fields.get("ndims") != "3" or fields.get("elementdatafile") != payload.name:
        raise ValueError("The MetaImage header must reference the uploaded 3D raw file by filename.")
    shape = [int(value) for value in fields.get("dimsize", "").split()]
    channels = int(fields.get("elementnumberofchannels", "1"))
    if len(shape) != 3 or min(shape) <= 0 or math.prod(shape) > MAX_VOXELS or channels != 1:
        raise ValueError("The MetaImage grid exceeds the supported 3D volume limit.")


def _validate_dicom(directory: Path) -> str:
    series = set()
    shape = set()
    count = 0
    tags = [
        "SeriesInstanceUID", "Rows", "Columns", "NumberOfFrames", "Modality",
        "ImagePositionPatient", "ImageOrientationPatient", "SamplesPerPixel",
    ]
    for path in directory.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() in {".mhd", ".mha"}:
            raise ValueError("A DICOM archive must contain DICOM slices.")
        try:
            data = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=tags, force=True)
            if not hasattr(data, "Rows"):
                continue
            rows, columns = int(data.Rows), int(data.Columns)
            uid = str(data.SeriesInstanceUID)
            if (
                data.Modality != "CT" or int(data.get("NumberOfFrames", 1)) != 1
                or int(data.get("SamplesPerPixel", 1)) != 1 or min(rows, columns) < 1
                or len(data.ImagePositionPatient) != 3 or len(data.ImageOrientationPatient) != 6 or not uid
            ):
                raise ValueError("DICOM archive must contain one single-frame CT series.")
        except (AttributeError, TypeError, OSError) as exc:
            raise ValueError("DICOM archive contains invalid slice metadata.") from exc
        series.add(uid)
        shape.add((rows, columns))
        count += 1
    if len(series) != 1 or len(shape) != 1 or count < 2:
        raise ValueError("Upload a ZIP containing exactly one CT series with at least two slices.")
    rows, columns = next(iter(shape))
    if count * rows * columns > MAX_VOXELS:
        raise ValueError("The DICOM grid exceeds the supported 3D volume limit.")
    return next(iter(series))


def create_app(*, pipeline_loader=None) -> FastAPI:
    settings = get_settings()
    root = settings.storage_dir / "scans"
    frontend = settings.repo_root / "frontend" / "index.html"
    load_pipeline = pipeline_loader or Pipeline.load
    auth_setting = settings.lungscope_api_token
    pipeline = None

    def scan_dir(scan_id):
        if not SCAN_ID.fullmatch(scan_id):
            raise HTTPException(status_code=404, detail="Unknown scan.")
        directory = root / scan_id
        if not (directory / "upload.json").is_file():
            raise HTTPException(status_code=404, detail="Unknown scan.")
        return directory

    def analyze(scan_id, progress):
        nonlocal pipeline
        if pipeline is None:
            pipeline = load_pipeline()
        case = scan_dir(scan_id)
        metadata = json.loads((case / "upload.json").read_text(encoding="utf-8"))
        new = case / f"analysis-{uuid.uuid4().hex}"
        try:
            pipeline.analyze_scan(case / "input" / metadata["source"], new, progress)
            pointer = case / "analysis.tmp"
            pointer.write_text(new.name, encoding="ascii")
            pointer.replace(case / "analysis.txt")
        except BaseException:
            shutil.rmtree(new, ignore_errors=True)
            raise

    @asynccontextmanager
    async def lifespan(app):
        root.mkdir(parents=True, exist_ok=True)
        app.state.queue = JobQueue(analyze)
        try:
            yield
        finally:
            app.state.queue.close()

    app = FastAPI(title="LungScope Research", lifespan=lifespan)

    @app.middleware("http")
    async def authorization(request: Request, call_next):
        if request.url.path.startswith("/api/"):
            if auth_setting and not hmac.compare_digest(
                request.headers.get("Authorization", "").encode("utf-8"),
                f"Bearer {auth_setting.get_secret_value()}".encode("utf-8"),
            ):
                return JSONResponse({"detail": "A valid bearer token is required."}, status_code=401)
            response = await call_next(request)
            response.headers["Cache-Control"] = "no-store"
            return response
        return await call_next(request)

    @app.get("/", response_class=FileResponse)
    def index():
        return FileResponse(frontend, media_type="text/html")

    @app.get("/api/health")
    def health():
        versions, digests = {}, {}
        if pipeline is not None:
            versions = pipeline.versions
            digests = {name: item["sha256"] for name, item in pipeline.entries.items()}
            state = "ready"
        else:
            state = "registered"
            try:
                manifest = json.loads((settings.weights_dir / "MANIFEST.json").read_text(encoding="utf-8"))
                for name in MODEL_NAMES:
                    version = manifest[name]["active"]
                    entry = manifest[name]["versions"][version]
                    if not (settings.weights_dir / entry["file"]).is_file():
                        raise FileNotFoundError
                    versions[name] = version
                    digests[name] = entry["sha256"]
            except (OSError, KeyError, ValueError, TypeError):
                state = "weights_unavailable"
        return {
            "status": state, "gpu_available": torch.cuda.is_available(), "model_versions": versions,
            "weights_sha256": digests, "device": str(pipeline.device) if pipeline is not None else None,
        }

    @app.post("/api/scans", status_code=201)
    def upload(files: list[UploadFile] = File(...)):
        scan_id = uuid.uuid4().hex
        case = root / scan_id
        input_dir = case / "input"
        try:
            names = [_filename(file) for file in files]
            suffixes = [Path(name).suffix.lower() for name in names]
            if suffixes == [".zip"]:
                input_dir.mkdir(parents=True)
                archive = case / "scan.zip"
                _save_upload(files[0], archive, MAX_UPLOAD)
                safe_extract(archive, input_dir, MAX_UPLOAD, MAX_FILES)
                _validate_dicom(input_dir)
                archive.unlink()
                source = "."
                fmt = "dicom"
            elif len(files) == 2 and ".mhd" in suffixes and ({".raw", ".zraw"} & set(suffixes)):
                input_dir.mkdir(parents=True)
                header_index = suffixes.index(".mhd")
                header, payload = (input_dir / names[header_index]), (input_dir / names[1 - header_index])
                _save_upload(files[header_index], header, MAX_HEADER)
                _save_upload(files[1 - header_index], payload, MAX_UPLOAD)
                _validate_mhd(header, payload)
                source, fmt = header.name, "mhd"
            else:
                raise ValueError("Upload a DICOM series ZIP or an .mhd header with its .raw or .zraw file.")
            (case / "upload.json").write_text(json.dumps({"source": source, "format": fmt}), encoding="utf-8")
        except (ValueError, zipfile.BadZipFile, RuntimeError) as exc:
            shutil.rmtree(case, ignore_errors=True)
            message = str(exc) if type(exc) is ValueError else "Could not read the uploaded DICOM ZIP."
            raise HTTPException(status_code=400, detail=message) from None
        except OSError:
            shutil.rmtree(case, ignore_errors=True)
            raise HTTPException(status_code=400, detail="The upload could not be stored.") from None
        return {"scan_id": scan_id, "format": fmt}

    @app.post("/api/scans/{scan_id}/infer", status_code=202)
    def infer(scan_id: str):
        scan_dir(scan_id)
        return {"job_id": app.state.queue.submit(scan_id)}

    @app.get("/api/jobs/{job_id}")
    def job(job_id: str):
        status = app.state.queue.status(job_id)
        if status is None:
            raise HTTPException(status_code=404, detail="Unknown job.")
        return status

    def result(scan_id):
        case = scan_dir(scan_id)
        try:
            selected = (case / "analysis.txt").read_text(encoding="ascii")
            directory = case / selected
            return directory, Result.model_validate_json((directory / "result.json").read_bytes())
        except FileNotFoundError:
            raise HTTPException(status_code=409, detail="No completed analysis is available for this scan.") from None

    @app.get("/api/scans/{scan_id}/nodules")
    def nodules(scan_id: str):
        return result(scan_id)[1]

    def nodule_record(scan_id, nodule_id):
        directory, report = result(scan_id)
        for record in report.nodules:
            if record.nodule_id == nodule_id:
                return directory / f"nodule-{nodule_id:03d}", record
        raise HTTPException(status_code=404, detail="Unknown nodule.")

    @app.get("/api/scans/{scan_id}/nodules/{nodule_id}/board")
    def board(scan_id: str, nodule_id: int):
        import numpy as np

        directory, record = nodule_record(scan_id, nodule_id)
        with np.load(directory / "ct.npz", allow_pickle=False) as data:
            shape = data["array"].shape
            spacing = data["spacing_xyz"].tolist()
        with np.load(directory / "mask.npz", allow_pickle=False) as data:
            axial_areas = np.count_nonzero(data["array"], axis=(1, 2))
        center = shape[0] // 2
        max_area_slices = np.flatnonzero(axial_areas == axial_areas.max())
        axial_review_index = int(max_area_slices[np.argmin(np.abs(max_area_slices - center))])
        return {
            "shape_zyx": shape, "spacing_xyz": spacing, "targets": TARGETS,
            "axial_review_index": axial_review_index,
            "probabilities": {**record.solidity_probs, "calcification": record.calcification_prob},
            "cam_inside_mask_ratio": record.cam_inside_mask_ratio,
        }

    @app.get("/api/scans/{scan_id}/nodules/{nodule_id}/slice")
    def section(scan_id: str, nodule_id: int, plane: str, index: int, layer: str,
                target: str = "solid", opacity: float = Query(0.55, ge=0, le=1)):
        directory, _ = nodule_record(scan_id, nodule_id)
        if plane not in PLANES:
            raise HTTPException(status_code=400, detail="Unknown plane.")
        try:
            png = slice_png(directory, plane, index, layer, target, opacity)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        return Response(png, media_type="image/png")

    return app
