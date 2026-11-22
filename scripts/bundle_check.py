"""Prove the registered release works from a clean standalone copy."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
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
            return client.get(f"/api/scans/{scan_id}/nodules").raise_for_status().json()
        if status["status"] == "failed":
            raise RuntimeError(status.get("error", "analysis failed"))
        time.sleep(2)
    raise TimeoutError(f"inference exceeded {timeout}s")


def _phantom_checks(mhd, dicom, truth):
    from math import dist

    rows = []
    for sphere in truth["spheres"]:
        target = sphere["center_xyz_mm"]
        diameter = sphere["diameter_mm"]
        if diameter == 6.0:
            continue
        nearest = [min(report["nodules"], key=lambda row: dist(row["position_mm"], target), default=None)
                   for report in (mhd, dicom)]
        if any(row is None or row["diameter_mean_mm"] is None for row in nearest):
            raise RuntimeError(f"new phantom sphere absent: {sphere['name']}")
        errors = [dist(row["position_mm"], target) for row in nearest]
        miss = [abs(row["diameter_mean_mm"] - diameter) for row in nearest]
        agreement = dist(nearest[0]["position_mm"], nearest[1]["position_mm"])
        rows.append({"sphere": sphere["name"], "centre_errors_mm": errors, "diameter_errors_mm": miss,
                     "mhd_dicom_difference_mm": agreement})
        if max(errors) > 2 or max(miss) > 1.5 or agreement > 0.5:
            raise RuntimeError(f"new phantom geometry gate failed: {rows[-1]}")
    if len(mhd["nodules"]) != len(dicom["nodules"]):
        raise RuntimeError("new phantom formats returned different nodule counts")
    for row in mhd["nodules"]:
        if min((dist(row["position_mm"], match["position_mm"]) for match in dicom["nodules"]), default=1) > 0.5:
            raise RuntimeError("new phantom has an unmatched DICOM and MHD finding")
    return rows


def check(bundle: Path, validation_scan: Path, validation_series_uid: str, timeout: int) -> dict:
    from lungscope.data.detector_shards import sha256_file
    from lungscope.data.splits import load_split, manifest_path
    import pandas as pd

    val = set(load_split("val").patient_id.astype(str))
    scans = pd.read_parquet(manifest_path())
    rows = scans[(scans.series_uid.astype(str) == validation_series_uid) & scans.patient_id.astype(str).isin(val)]
    if rows.empty:
        raise ValueError("the supplied validation series is not in the frozen validation split")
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
    venv.EnvBuilder(with_pip=True, system_site_packages=True).create(venv_dir)
    interpreter = venv_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    subprocess.run([str(interpreter), "-m", "pip", "install", "-r", "requirements.txt"], cwd=bundle, check=True)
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
            mhd = _upload(client, fixture / "phantom.mhd", timeout)
            dicom = _upload(client, archive, timeout)
            geometry = _phantom_checks(mhd, dicom, truth)
            real = _upload(client, validation_scan, timeout)
            for result in (mhd, dicom, real):
                if result["weights_sha256"] != health["weights_sha256"]:
                    raise RuntimeError("bundle result used different model weights from health")
        finally:
            server.terminate()
            try:
                server.wait(timeout=20)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=10)
    report = {"health": health, "phantom_seed": 116, "phantom_geometry": geometry,
              "validation_series_uid": validation_series_uid, "validation_findings": len(real["nodules"])}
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
