"""Synthetic integration fixture. These checks do not certify trained weights."""

from __future__ import annotations

import io
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from backend.app import create_app
from lungscope.pipeline.infer import Pipeline
from lungscope.settings import reload_settings
from scripts.make_phantom import make_phantom


class ThresholdFixture(torch.nn.Module):
    def forward(self, x):
        axes = [torch.arange(size, device=x.device) - size // 2 for size in x.shape[-3:]]
        z, y, xx = torch.meshgrid(*axes, indexing="ij")
        local = z**2 + y**2 + xx**2 < 11**2
        return torch.where((x > 0.20) & local, 8.0, -8.0)


class GradientFixture(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer4 = torch.nn.Conv3d(2, 4, 3, padding=1, stride=8)
        generator = torch.Generator().manual_seed(19)
        self.layer4.weight.data.copy_(torch.rand(self.layer4.weight.shape, generator=generator))

    def forward(self, x):
        return self.layer4(x).mean(dim=(2, 3, 4))


@pytest.fixture
def app_case(tmp_path, monkeypatch):
    monkeypatch.setenv("LUNGSCOPE_STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("LUNGSCOPE_API_TOKEN", "fixture-access")
    reload_settings()
    fixture = tmp_path / "phantom"
    truth = make_phantom(fixture)
    entries = {
        "detector": {"sha256": "fixture", "preprocessing": {}},
        "segmenter": {"sha256": "fixture", "preprocessing": {"input_size": 96, "window": [-1000, 400]}},
        "classifier": {"sha256": "fixture", "preprocessing": {
            "input_size": 64, "windows": [[-1000, 400], [-200, 1500]],
        }, "thresholds": {"calcification": 0.5}},
    }
    pipeline = Pipeline(
        {"segmenter": ThresholdFixture(), "classifier": GradientFixture()}, entries,
        {name: "synthetic-fixture" for name in entries}, torch.device("cpu"),
    )
    pipeline.detect = lambda _: [
        {"center_xyz": row["center_xyz_mm"], "score": 0.9} for row in truth["spheres"]
    ]
    with TestClient(create_app(pipeline_loader=lambda: pipeline)) as client:
        yield client, pipeline, fixture
    monkeypatch.undo()
    reload_settings()


def infer(client, files, headers):
    response = client.post("/api/scans", files=files, headers=headers)
    assert response.status_code == 201, response.text
    scan_id = response.json()["scan_id"]
    job_id = client.post(f"/api/scans/{scan_id}/infer", headers=headers).json()["job_id"]
    for _ in range(150):
        job = client.get(f"/api/jobs/{job_id}", headers=headers).json()
        if job["status"] in {"done", "failed"}:
            assert job["status"] == "done", job
            break
        time.sleep(0.1)
    else:
        pytest.fail("fixture inference timed out")
    url = f"/api/scans/{scan_id}/nodules"
    return url, client.get(url, headers=headers).json()


def test_both_formats_linked_board_and_empty_state(app_case, tmp_path):
    client, pipeline, fixture = app_case
    auth = {"Authorization": "Bearer fixture-access"}
    pair = [
        ("files", ("phantom.mhd", (fixture / "phantom.mhd").read_bytes())),
        ("files", ("phantom.raw", (fixture / "phantom.raw").read_bytes())),
    ]
    path, mhd = infer(client, pair, auth)
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as out:
        for path_to_slice in sorted(fixture.rglob("*.dcm")):
            out.write(path_to_slice, path_to_slice.name)
    _, dicom = infer(client, [("files", ("phantom.zip", archive.getvalue()))], auth)
    assert mhd["source_format"] == "mhd"
    assert dicom["source_format"] == "dicom"
    assert len(mhd["nodules"]) == len(dicom["nodules"]) == 3
    for a, b in zip(mhd["nodules"], dicom["nodules"]):
        assert a["coordinate_system"] == "DICOM_LPS"
        assert a["position_mm"] == pytest.approx(b["position_mm"], abs=0.5)
        assert a["diameter_mean_mm"] > 0 and a["volume_mm3"] > 0
    board = client.get(path + "/1/board", headers=auth).json()
    assert board["shape_zyx"] == [64] * 3
    assert set(board["targets"]) == {"ggo", "part_solid", "solid", "calcification"}
    scan_id = path.split("/")[-2]
    mask_file, = (tmp_path / "storage" / "scans" / scan_id).glob("analysis-*/nodule-001/mask.npz")
    with np.load(mask_file, allow_pickle=False) as archive:
        stored_mask = dict(archive)
    axial_areas = np.count_nonzero(stored_mask["array"], axis=(1, 2))
    assert axial_areas[board["axial_review_index"]] == axial_areas.max() > 0
    # Cover an off-centre mask, where the former fixed slice could hide the finding.
    entries = stored_mask["array"]
    entries.fill(False)
    entries[20, 22:26, 28:32] = True
    np.savez_compressed(mask_file, **stored_mask)
    board = client.get(path + "/1/board", headers=auth).json()
    assert board["axial_review_index"] == 20
    pixels = {}
    for layer, target in [("ct", "solid"), ("mask", "solid"), ("cam", "solid"), ("cam", "ggo")]:
        section = client.get(path + "/1/slice", headers=auth, params={
            "plane": "axial", "index": board["axial_review_index"], "layer": layer, "target": target,
        })
        assert section.status_code == 200
        png = Image.open(io.BytesIO(section.content))
        assert png.size == (64, 64) and png.format == "PNG"
        pixels[layer, target] = section.content
    assert pixels["cam", "solid"] != pixels["cam", "ggo"]
    assert len(client.get("/api/health", headers=auth).json()["model_versions"]) == 3
    pipeline.detect = lambda _: []
    _, empty = infer(client, pair, auth)
    assert empty["nodules"] == []


def test_upload_errors_and_api_authorization(app_case, tmp_path):
    client, _, _ = app_case
    auth = {"Authorization": "Bearer fixture-access"}
    assert client.get("/api/health").status_code == 401
    bad = io.BytesIO()
    with zipfile.ZipFile(bad, "w") as out:
        out.writestr("../evil.txt", "outside")
    assert client.post("/api/scans", files=[("files", ("scan.zip", bad.getvalue()))], headers=auth).status_code == 400
    assert not list(Path(tmp_path).rglob("evil.txt"))
    response = client.post("/api/scans", files=[("files", ("scan.jpg", b"wrong"))], headers=auth)
    assert response.status_code == 400 and "DICOM" in response.json()["detail"]
