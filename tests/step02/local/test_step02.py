"""Step 02 gate: scan loading, geometry, phantom.

Runs on the workstation: it needs numpy, scipy, SimpleITK and pydicom (no torch, no
GPU, no dataset), so it is a `local` gate. The phantom is generated once by
`scripts/make_phantom.py`; if it is absent the session fixture builds it.

Every assertion is one of the gate lines in `STEPS.md` step 02.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
PHANTOM = REPO_ROOT / "data" / "fixtures" / "phantom"

pytest.importorskip("scipy")
pytest.importorskip("SimpleITK")
pytest.importorskip("pydicom")


def _import_io():
    """Import the io modules, adding src to the path for an uninstalled tree."""
    src = REPO_ROOT / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    from lungscope.io import geometry, load

    return load, geometry


@pytest.fixture(scope="session")
def phantom() -> Path:
    """The phantom, built on demand so the gate is self-contained."""
    if not (PHANTOM / "truth.json").exists():
        subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "make_phantom.py"), "--out", str(PHANTOM)],
            check=True,
            capture_output=True,
        )
    return PHANTOM


@pytest.fixture(scope="session")
def truth(phantom: Path) -> dict:
    return json.loads((phantom / "truth.json").read_text())


@pytest.fixture(scope="module")
def both_phantoms():
    """Load the phantom both ways once; most tests reuse the two scans."""
    load, _ = _import_io()
    base = _ensure_phantom()
    return load.load_scan(base / "phantom.mhd"), load.load_scan(base / "dicom")


def _ensure_phantom() -> Path:
    if not (PHANTOM / "truth.json").exists():
        subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "make_phantom.py"), "--out", str(PHANTOM)],
            check=True,
            capture_output=True,
        )
    return PHANTOM


# ------------------------------------------------------- equal from both formats


def test_dicom_and_mhd_agree() -> None:
    """Same array, same geometry, whether the phantom is read as DICOM or as .mhd."""
    load, _ = _import_io()
    base = _ensure_phantom()
    from_mhd = load.load_scan(base / "phantom.mhd")
    from_dicom = load.load_scan(base / "dicom")

    assert from_mhd.array.shape == from_dicom.array.shape
    difference = int(np.abs(from_mhd.array.astype(np.int32) - from_dicom.array.astype(np.int32)).max())
    assert difference == 0, f"max abs array difference was {difference}, expected 0"

    assert np.allclose(from_mhd.spacing_xyz, from_dicom.spacing_xyz, atol=1e-6), (
        f"spacing mhd={from_mhd.spacing_xyz} dicom={from_dicom.spacing_xyz}"
    )
    assert np.allclose(from_mhd.origin_xyz, from_dicom.origin_xyz, atol=1e-4), (
        f"origin mhd={from_mhd.origin_xyz} dicom={from_dicom.origin_xyz}"
    )
    assert np.allclose(from_mhd.direction, from_dicom.direction, atol=1e-6)


# --------------------------------------------------------- coordinate round trip


def test_world_voxel_round_trip() -> None:
    """`world_to_voxel(voxel_to_world(p))` returns p within 0.01 mm, for 100 points."""
    load, geometry = _import_io()
    scan = load.load_scan(_ensure_phantom() / "phantom.mhd")

    rng = np.random.default_rng(0)
    zyx = rng.uniform(low=[0, 0, 0], high=[159, 255, 255], size=(100, 3))
    world = geometry.voxel_to_world_many(scan, zyx)
    back = geometry.world_to_voxel_many(scan, world)

    error = np.abs(back - zyx).max()
    assert error <= 0.01, f"round-trip error {error:.6f} mm exceeds 0.01 mm"


def test_round_trip_single_point_api() -> None:
    """The scalar API must agree with the vectorised one."""
    load, geometry = _import_io()
    scan = load.load_scan(_ensure_phantom() / "phantom.mhd")
    point = (57.0, 128.0, 33.0)
    world = geometry.voxel_to_world(scan, point)
    back = geometry.world_to_voxel(scan, world)
    assert np.allclose(back, point, atol=1e-9)


def test_axes_are_not_transposed() -> None:
    """A z-only step must move the point in z by the z spacing, not by the x spacing."""
    _, geometry = _import_io()
    from lungscope.io.geometry import Scan

    scan = Scan(
        array=np.zeros((10, 20, 30), dtype=np.int16),
        spacing_xyz=(0.7, 0.8, 1.25),
        origin_xyz=(1.0, 2.0, 3.0),
    )
    base = geometry.voxel_to_world(scan, (0, 0, 0))
    assert np.allclose(base, [1.0, 2.0, 3.0])

    step_z = geometry.voxel_to_world(scan, (1, 0, 0)) - base
    step_y = geometry.voxel_to_world(scan, (0, 1, 0)) - base
    step_x = geometry.voxel_to_world(scan, (0, 0, 1)) - base
    assert np.allclose(step_z, [0.0, 0.0, 1.25]), f"z step was {step_z}"
    assert np.allclose(step_y, [0.0, 0.8, 0.0]), f"y step was {step_y}"
    assert np.allclose(step_x, [0.7, 0.0, 0.0]), f"x step was {step_x}"


# ------------------------------------------------------------ phantom HU at truth


@pytest.mark.parametrize("index", [0, 1, 2])
def test_sphere_centre_has_its_hu(index: int) -> None:
    """The voxel at `world_to_voxel(truth centre)` holds the sphere's HU, +-5."""
    load, geometry = _import_io()
    base = _ensure_phantom()
    scan = load.load_scan(base / "phantom.mhd")
    truth = json.loads((base / "truth.json").read_text())

    sphere = truth["spheres"][index]
    zyx = geometry.world_to_voxel(scan, sphere["center_xyz_mm"])
    z, y, x = (int(round(v)) for v in zyx)

    assert 0 <= z < scan.array.shape[0], f"{sphere['name']}: z={z} out of range"
    assert 0 <= y < scan.array.shape[1], f"{sphere['name']}: y={y} out of range"
    assert 0 <= x < scan.array.shape[2], f"{sphere['name']}: x={x} out of range"

    actual = int(scan.array[z, y, x])
    assert abs(actual - sphere["hu"]) <= 5, (
        f"{sphere['name']}: HU at centre was {actual}, expected {sphere['hu']} +-5"
    )


# --------------------------------------------------------------------- crop_roi


def test_crop_roi_centre_maps_back_to_truth() -> None:
    """8 mm sphere at 1 mm: sphere in the centre voxel, ROI centre within 0.5 mm."""
    load, geometry = _import_io()
    base = _ensure_phantom()
    scan = load.load_scan(base / "phantom.mhd")
    truth = json.loads((base / "truth.json").read_text())
    sphere = next(s for s in truth["spheres"] if s["name"] == "solid_8mm")

    roi = geometry.crop_roi(
        scan,
        center_xyz_mm=sphere["center_xyz_mm"],
        size_vox=32,
        spacing_xyz=(1.0, 1.0, 1.0),
    )

    assert roi.array.shape == (32, 32, 32)
    assert np.allclose(roi.spacing_xyz, (1.0, 1.0, 1.0))

    center = tuple(int(v) for v in roi.center_zyx)
    # Centre voxel is inside the 8 mm sphere: radius 4 mm, so a 4 mm half-cube.
    assert abs(int(roi.array[center]) - sphere["hu"]) <= 5, (
        f"centre voxel HU {int(roi.array[center])} vs sphere {sphere['hu']}"
    )

    mapped = geometry.voxel_to_world(roi, roi.center_zyx)
    error = float(np.linalg.norm(np.asarray(mapped) - np.asarray(sphere["center_xyz_mm"])))
    assert error <= 0.5, f"ROI centre mapped to {mapped}, error {error:.4f} mm > 0.5 mm"


def test_crop_roi_pads_outside_air() -> None:
    """A crop straddling the volume edge is padded with the requested HU, not zeros."""
    load, geometry = _import_io()
    scan = load.load_scan(_ensure_phantom() / "phantom.mhd")
    corner = geometry.voxel_to_world(scan, (0, 0, 0))
    roi = geometry.crop_roi(scan, center_xyz_mm=corner, size_vox=16, spacing_xyz=(1.0, 1.0, 1.0))
    assert int(roi.array.min()) == -1000


# ----------------------------------------------------------------- error paths


def test_missing_middle_slice_raises_bad_geometry() -> None:
    """Removing one slice from the middle makes the spacing irregular."""
    load, _ = _import_io()
    from lungscope.errors import BadGeometry

    destination = REPO_ROOT / "data" / "fixtures" / "phantom_gap"
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(_ensure_phantom() / "dicom", destination)

    files = sorted(destination.glob("*.dcm"))
    files[len(files) // 2].unlink()

    with pytest.raises(BadGeometry):
        load.load_scan(destination)
    shutil.rmtree(destination, ignore_errors=True)


def test_png_raises_unsupported_input() -> None:
    """A `.png` is not a scan."""
    load, _ = _import_io()
    from lungscope.errors import UnsupportedInput

    probe = REPO_ROOT / "data" / "fixtures" / "not_a_scan.png"
    probe.parent.mkdir(parents=True, exist_ok=True)
    probe.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 64)
    try:
        with pytest.raises(UnsupportedInput):
            load.load_scan(probe)
        with pytest.raises(UnsupportedInput):
            load.detect_format(probe)
    finally:
        probe.unlink(missing_ok=True)


def test_detect_format_finds_both() -> None:
    load, _ = _import_io()
    base = _ensure_phantom()
    assert load.detect_format(base / "phantom.mhd") == "mhd"
    assert load.detect_format(base / "dicom") == "dicom"


# ------------------------------------------------------------------- resample


def test_resample_nearest_keeps_mask_values() -> None:
    """Masks are resampled nearest-neighbour, so they stay binary."""
    _, geometry = _import_io()
    from lungscope.io.geometry import Scan

    mask = np.zeros((20, 20, 20), dtype=np.int16)
    mask[8:12, 8:12, 8:12] = 1
    scan = Scan(array=mask, spacing_xyz=(1.0, 1.0, 1.0), origin_xyz=(0.0, 0.0, 0.0))

    resampled = geometry.resample(scan, (0.7, 0.7, 0.7), is_mask=True)
    assert set(np.unique(resampled.array)) <= {0, 1}, "nearest resampling invented values"


def test_resample_updates_geometry() -> None:
    """Spacing changes and the extent stays centred."""
    _, geometry = _import_io()
    load, _ = _import_io()
    scan = load.load_scan(_ensure_phantom() / "phantom.mhd")

    target = (1.0, 1.0, 1.0)
    resampled = geometry.resample(scan, target)
    assert np.allclose(resampled.spacing_xyz, target)
    assert resampled.array.shape != scan.array.shape

    # The volume centre must not move by more than one target voxel.
    before = geometry.voxel_to_world(scan, np.asarray(scan.shape_zyx) / 2.0)
    after = geometry.voxel_to_world(resampled, np.asarray(resampled.shape_zyx) / 2.0)
    assert np.linalg.norm(before - after) < 1.5, f"centre moved {np.linalg.norm(before-after):.3f} mm"



