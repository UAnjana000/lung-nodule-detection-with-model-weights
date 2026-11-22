"""Prove the registered release works from a clean standalone copy."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import venv
import zipfile
from contextlib import ExitStack
from pathlib import Path

import httpx

from make_phantom import make_phantom

REPO = Path(__file__).resolve().parents[1]
TASKS = {"detector", "segmenter", "classifier"}


def _upload_files(case: Path):
    if case.is_file() and case.suffix.lower() == ".zip":
        return [case]
    if case.is_file() and case.suffix.lower() == ".mhd":
        for line in case.read_text(encoding="ascii").splitlines():
            key, _, value = line.partition("=")
            if key.strip() == "ElementDataFile":
                return [case, case.with_name(value.strip())]
    raise ValueError("validation input must be a DICOM ZIP or a MetaImage header with its pair")


def _verify_validation_input(case: Path, series_uid: str, reference_paths) -> list[dict]:
    from backend.app import MAX_FILES, MAX_UPLOAD, _validate_dicom, _validate_mhd
    from backend.jobs import safe_extract
    from lungscope.data.detector_shards import sha256_file

    files = _upload_files(case)
    uploaded = [sha256_file(path) for path in files]
    if len(files) == 1:
        with tempfile.TemporaryDirectory(prefix="lungscope-bundle-validation-") as directory:
            extracted = Path(directory)
            safe_extract(case, extracted, MAX_UPLOAD, MAX_FILES)
            if _validate_dicom(extracted) != series_uid:
                raise ValueError("DICOM upload series does not match the frozen validation record")
    else:
        _validate_mhd(*files)
        matching = False
        for reference in map(Path, reference_paths):
            if reference.suffix.lower() == ".mhd" and reference.is_file():
                expected = _upload_files(reference)
                if all(path.is_file() for path in expected) and [sha256_file(path) for path in expected] == uploaded:
                    matching = True
                    break
        if not matching:
            raise ValueError("MetaImage upload must match the frozen validation scan and payload")
    return [{"bytes": path.stat().st_size, "sha256": digest} for path, digest in zip(files, uploaded)]


def _upload(client, case, timeout):
    with ExitStack() as stack:
        files = [
            ("files", (path.name, stack.enter_context(path.open("rb")), "application/octet-stream"))
            for path in _upload_files(case)
        ]
        response = client.post("/api/scans", files=files)
        response.raise_for_status()
    scan_id = response.json()["scan_id"]
    job = client.post(f"/api/scans/{scan_id}/infer").raise_for_status().json()["job_id"]
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = client.get(f"/api/jobs/{job}").raise_for_status().json()
        if status["status"] == "done":
            result = client.get(f"/api/scans/{scan_id}/nodules").raise_for_status().json()
            return scan_id, result
        if status["status"] == "failed":
            raise RuntimeError(status.get("error", "analysis failed"))
        time.sleep(2)
    raise TimeoutError(f"inference exceeded {timeout}s")


def _verify_real_board(client, scan_id: str, result: dict) -> dict:
    from PIL import Image

    from lungscope.explain.gradcam import TARGETS

    finding = next((row for row in result["nodules"] if row["measurement"] is not None), None)
    if finding is None:
        raise RuntimeError("the validation upload produced no measurable finding to verify")
    route = f"/api/scans/{scan_id}/nodules/{finding['nodule_id']}"
    board = client.get(f"{route}/board").raise_for_status().json()
    if board["shape_zyx"] != [64, 64, 64] or board["spacing_xyz"] != [1.0, 1.0, 1.0]:
        raise RuntimeError("validation board has unexpected crop geometry")
    if set(board["targets"]) != set(TARGETS):
        raise RuntimeError("validation board lacks the classifier targets")
    layers = [("ct", "solid"), ("mask", "solid")] + [("cam", target) for target in TARGETS]
    previews = {}
    for layer, target in layers:
        response = client.get(f"{route}/slice", params={"plane": "axial", "index": 32,
                                                       "layer": layer, "target": target}).raise_for_status()
        with Image.open(io.BytesIO(response.content)) as png:
            if png.format != "PNG" or png.size != (64, 64):
                raise RuntimeError("validation board returned an invalid PNG")
            png.load()
        key = f"cam_{target}" if layer == "cam" else layer
        previews[key] = hashlib.sha256(response.content).hexdigest()
    unique_cams = len({previews[f"cam_{target}"] for target in TARGETS})
    return {"nodule_id": finding["nodule_id"], "diameter_mean_mm": finding["diameter_mean_mm"],
            "volume_mm3": finding["volume_mm3"], "distinct_target_previews": unique_cams,
            "slice_png_sha256": previews}


def _phantom_report(mhd, dicom, truth):
    from math import dist
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist

    reports = (mhd["nodules"], dicom["nodules"])
    rows = []
    for sphere in truth["spheres"]:
        target = sphere["center_xyz_mm"]
        diameter = sphere["diameter_mm"]
        nearest = [min(nodules, key=lambda row: dist(row["position_mm"], target), default=None)
                   for nodules in reports]
        errors = [dist(row["position_mm"], target) if row else None for row in nearest]
        miss = [abs(row["diameter_mean_mm"] - diameter) if row and row["diameter_mean_mm"] is not None else None
                for row in nearest]
        agreement = dist(*(row["position_mm"] for row in nearest)) if all(nearest) else None
        rows.append({"sphere": sphere["name"], "diameter_mm": diameter, "centre_errors_mm": errors,
                     "diameter_errors_mm": miss, "mhd_dicom_difference_mm": agreement})
    required = [row for row in rows if row["diameter_mm"] in (8.0, 12.0)]
    geometry = len(required) == 2 and all(
        all(value is not None and value <= limit for value in row[field])
        for row in required for field, limit in (("centre_errors_mm", 2.0), ("diameter_errors_mm", 1.5))
    )
    cross_format = len(reports[0]) == len(reports[1])
    if cross_format and reports[0]:
        positions = [[row["position_mm"] for row in nodules] for nodules in reports]
        outside_tolerance = cdist(*positions) > 0.5
        left, right = linear_sum_assignment(outside_tolerance)
        cross_format = not bool(outside_tolerance[left, right].any())
    return {"phantom_geometry": geometry, "dicom_mhd_agreement": cross_format, "sphere_errors": rows}


def _phantom_checks(mhd, dicom, truth):
    report = _phantom_report(mhd, dicom, truth)
    if not report["phantom_geometry"] or not report["dicom_mhd_agreement"]:
        raise RuntimeError(f"new phantom gate failed: {report}")
    return report["sphere_errors"]


def check(bundle: Path, validation_scan: Path, validation_series_uid: str, timeout: int) -> dict:
    from lungscope.data.detector_shards import sha256_file
    from lungscope.data.splits import load_split, manifest_path
    import pandas as pd

    val = set(load_split("val").patient_id.astype(str))
    scans = pd.read_parquet(manifest_path())
    rows = scans[(scans.series_uid.astype(str) == validation_series_uid)
                 & scans.patient_id.astype(str).isin(val) & scans.readable.fillna(False)]
    if rows.empty:
        raise ValueError("the supplied series is not a readable scan in the frozen validation split")
    validation_files = _verify_validation_input(validation_scan, validation_series_uid, rows.path)
    for directory in (REPO / "src", REPO / "backend"):
        if any("/home/jl_fs" in path.read_text(encoding="utf-8") for path in directory.rglob("*.py")):
            raise ValueError("legacy filesystem path found in standalone runtime")
    bundle.mkdir(parents=True, exist_ok=False)
    for name in ("src", "backend", "frontend", "model_weights"):
        shutil.copytree(REPO / name, bundle / name, ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("pyproject.toml", "requirements.txt", "README.md"):
        shutil.copy2(REPO / name, bundle)

    manifest = json.loads((bundle / "model_weights/MANIFEST.json").read_text(encoding="utf-8"))
    for name in TASKS:
        block = manifest[name]
        entry = block["versions"][block["active"]]
        if sha256_file(bundle / "model_weights" / entry["file"]) != entry["sha256"]:
            raise ValueError(f"unverified bundled weight: {name}")

    venv_dir = bundle / ".venv"
    venv.EnvBuilder(with_pip=True).create(venv_dir)
    interpreter = venv_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    pip = [str(interpreter), "-m", "pip", "install"]
    subprocess.run([*pip, "--index-url", "https://download.pytorch.org/whl/cpu",
                    "torch==2.15.0+cpu", "torchvision==0.29.2+cpu"], cwd=bundle, check=True)
    subprocess.run([*pip, "-r", "requirements.txt", "monai==1.6.1"], cwd=bundle, check=True)
    env = {name: value for name, value in os.environ.items() if not name.upper().startswith("LUNGSCOPE_")}
    env.update(PYTHONPATH=str(bundle / "src"), PYTHONUNBUFFERED="1")
    for variable, folder in (
        ("LUNGSCOPE_DATA_DIR", "data"), ("LUNGSCOPE_RUNS_DIR", "runs"),
        ("LUNGSCOPE_STORAGE_DIR", "storage"), ("LUNGSCOPE_WEIGHTS_STAGING", "staging"),
    ):
        target = bundle / folder
        target.mkdir()
        env[variable] = str(target)
    fixture = bundle / "uploads" / "new-phantom"
    truth = make_phantom(fixture, seed=116)
    archive = fixture / "phantom.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as out:
        for path in sorted((fixture / "dicom").glob("*.dcm")):
            out.write(path, path.name)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    command = [str(interpreter), "-m", "uvicorn", "backend.app:create_app", "--factory",
               "--host", "127.0.0.1", "--port", str(port), "--no-access-log"]
    print("BUNDLE_SERVER", " ".join(command), flush=True)
    with (bundle / "server.log").open("wb") as log, httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=60) as client:
        server = subprocess.Popen(command, env=env, cwd=bundle, stdout=log, stderr=log)
        try:
            for _ in range(120):
                if server.poll() is not None:
                    raise RuntimeError("standalone server exited; inspect server.log")
                try:
                    health = client.get("/api/health").raise_for_status().json()
                    break
                except httpx.ConnectError:
                    time.sleep(1)
            else:
                raise TimeoutError("standalone server never became available")
            if health["status"] != "registered" or set(health["model_versions"]) != TASKS:
                raise RuntimeError("standalone health response lacks registered models")
            _, mhd = _upload(client, fixture / "phantom.mhd", timeout)
            _, dicom = _upload(client, archive, timeout)
            geometry = _phantom_checks(mhd, dicom, truth)
            real_id, real = _upload(client, validation_scan, timeout)
            for result in (mhd, dicom, real):
                if result["weights_sha256"] != health["weights_sha256"]:
                    raise RuntimeError("bundle result used different model weights from health")
            board = _verify_real_board(client, real_id, real)
        finally:
            server.terminate()
            try:
                server.wait(timeout=20)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=10)
    report = {"health": health, "phantom_seed": 116, "phantom_geometry": geometry,
              "validation_series_uid": validation_series_uid, "validation_files": validation_files,
              "validation_findings": len(real["nodules"]), "validation_board": board}
    (bundle / "bundle_receipt.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("BUNDLE OK", flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--validation-scan", type=Path, required=True)
    parser.add_argument("--validation-series-uid", required=True)
    parser.add_argument("--job-timeout", type=int, default=1800)
    args = parser.parse_args(argv)
    check(args.out.resolve(), args.validation_scan.resolve(), args.validation_series_uid, args.job_timeout)


if __name__ == "__main__":
    main()
