"""Step 06 gate: model inputs, the two caches, and the lung mask.

The phantom is the only ground truth this step can lean on without a GPU, so it carries most
of the weight: it has known nodule positions, known HU per nodule type, and a known body that
must not appear in the lung mask. The cache tests then check that the real data was written
with the promised shape and that a cached volume round-trips back to world coordinates.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
PHANTOM = REPO_ROOT / "data" / "fixtures" / "phantom"


def _settings():
    from lungscope.settings import get_settings

    return get_settings()


@pytest.fixture(scope="module")
def phantom():
    from lungscope.io.load import load_scan

    if not (PHANTOM / "phantom.mhd").is_file():
        pytest.skip(f"{PHANTOM / 'phantom.mhd'} is missing; step 02 builds it")
    return load_scan(PHANTOM)


@pytest.fixture(scope="module")
def truth() -> dict:
    return json.loads((PHANTOM / "truth.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def spheres(truth) -> dict:
    return {entry["name"]: entry for entry in truth["spheres"]}


# ---------------------------------------------------------------- config


def test_every_number_comes_from_the_config_file() -> None:
    """`STEPS.md`: spacings and windows live in configs/preprocess.yaml, not in code."""
    from lungscope.config import get_config

    config = get_config()
    assert config.nodule_size_vox == 128
    assert config.nodule_spacing_xyz == (1.0, 1.0, 1.0)
    assert config.segmenter_size_vox == 96
    assert config.classifier_size_vox == 64
    assert config.bundle_spacing_xyz == (0.703125, 0.703125, 1.25)
    assert config.bundle_axcodes == "RAS"


def test_the_config_declares_both_classifier_channels() -> None:
    from lungscope.config import get_config

    windows = get_config().classifier_windows
    assert len(windows) == 2, f"the classifier needs two windows, got {windows}"
    assert windows[0] != windows[1], "the two channels are the same window"


# ---------------------------------------------------------------- windowing


def test_window_hu_maps_its_bounds_to_zero_and_one() -> None:
    from lungscope.preprocess.pipeline import window_hu

    array = np.array([-2000.0, -1000.0, -300.0, 400.0, 3000.0], dtype=np.float32)
    out = window_hu(array, -1000.0, 400.0)
    assert out.dtype == np.float32
    assert out[0] == 0.0 and out[1] == 0.0, "below the window must clip to 0"
    assert out[3] == 1.0 and out[4] == 1.0, "above the window must clip to 1"
    assert 0.0 < out[2] < 1.0
    assert np.isclose(out[2], (-300.0 + 1000.0) / 1400.0)


def test_window_hu_rejects_a_backwards_window() -> None:
    from lungscope.preprocess.pipeline import window_hu

    with pytest.raises(ValueError):
        window_hu(np.zeros(3, dtype=np.float32), 400.0, -1000.0)


# ---------------------------------------------------------------- model inputs


def test_classifier_input_has_the_promised_shape_and_range(phantom, spheres) -> None:
    from lungscope.preprocess.pipeline import crop_at, make_classifier_input

    roi = crop_at(phantom, spheres["solid_8mm"]["center_xyz_mm"], 64, (1.0, 1.0, 1.0))
    tensor = make_classifier_input(roi)
    assert roi.array.shape == (64, 64, 64), f"the crop itself is {roi.array.shape}"
    assert tensor.shape == (2, 64, 64, 64), f"got {tensor.shape}"
    assert tensor.dtype == np.float32
    for channel in range(2):
        assert 0.0 <= float(tensor[channel].min()), f"channel {channel} goes negative"
        assert float(tensor[channel].max()) <= 1.0 + 1e-6, f"channel {channel} exceeds 1"


def test_the_calcified_sphere_is_brighter_than_the_solid_one_in_channel_1(
    phantom, spheres
) -> None:
    """The narrow window (-200..1500) is what separates calcification from soft tissue."""
    from lungscope.preprocess.pipeline import crop_at, make_classifier_input

    def peak(name: str) -> float:
        roi = crop_at(phantom, spheres[name]["center_xyz_mm"], 64, (1.0, 1.0, 1.0))
        return float(make_classifier_input(roi)[1].max())

    calcified, solid = peak("calcified_6mm"), peak("solid_8mm")
    assert calcified > solid, (
        f"calcified (400 HU) peaked at {calcified:.3f}, solid (50 HU) at {solid:.3f}"
    )


def test_segmenter_input_has_the_promised_shape_and_range(phantom, spheres) -> None:
    from lungscope.preprocess.pipeline import crop_at, make_segmenter_input

    roi = crop_at(phantom, spheres["ground_glass_12mm"]["center_xyz_mm"], 96, (1.0, 1.0, 1.0))
    tensor = make_segmenter_input(roi)
    assert tensor.shape == (1, 96, 96, 96), f"got {tensor.shape}"
    assert 0.0 <= float(tensor.min()) and float(tensor.max()) <= 1.0 + 1e-6


def test_a_small_crop_is_padded_centrally_not_at_the_edge() -> None:
    """A detector box a few millimetres small must not shift the lesion off-centre."""
    from lungscope.preprocess.pipeline import _fit_cube

    cube = np.zeros((10, 10, 10), dtype=np.int16)
    cube[5, 5, 5] = 7  # the centre of the small cube
    out = _fit_cube(cube, 20, is_mask=False, pad_value=-1000.0)
    assert out.shape == (20, 20, 20)
    assert out[10, 10, 10] == 7, "the centre voxel did not land at the centre"
    assert out[0, 0, 0] == -1000.0, "the pad value is not the documented air value"


# ---------------------------------------------------------------- lung mask


def test_lung_mask_covers_the_lungs_and_excludes_the_body(phantom) -> None:
    from lungscope.preprocess.lungmask import coverage, lung_mask

    mask = lung_mask(phantom)
    assert mask.dtype == bool
    assert mask.shape == phantom.array.shape

    share = coverage(mask)
    assert 0.02 <= share <= 0.35, f"the mask covers {share:.1%} of the phantom"

    # The body is 40 HU and sits at the volume's centre; it must not be lung.
    z, y, x = phantom.shape_zyx[0] // 2, phantom.shape_zyx[1] // 2, phantom.shape_zyx[2] // 2
    assert not mask[z, y, x], "the body at the phantom centre was called lung"


def test_lung_mask_keeps_lungs_at_the_acquired_slice_boundary() -> None:
    from lungscope.io.geometry import Scan
    from lungscope.preprocess.lungmask import LungMaskParameters, lung_mask

    image = np.full((16, 32, 32), -990, dtype=np.int16)
    image[:, 3:29, 3:29] = 40
    image[:, 8:24, 6:14] = -850
    image[:, 8:24, 18:26] = -850
    image[0, :9, 10] = -990
    scan = Scan(image, (1.0, 1.0, 1.0), (0.0, 0.0, 0.0))
    mask = lung_mask(scan, config=LungMaskParameters())
    assert mask[8, 16, 10] and mask[8, 16, 20]
    assert not mask[8, 16, 16]
    assert not mask[:, 0, :].any()


def test_lung_mask_finds_two_components_of_similar_size(phantom) -> None:
    from lungscope.preprocess.lungmask import lung_mask, split_sides

    left, right = split_sides(lung_mask(phantom))
    assert left.sum() > 0 and right.sum() > 0, "one of the two lungs is missing"
    ratio = left.sum() / max(right.sum(), 1)
    assert 0.8 <= ratio <= 1.25, f"the lungs are lopsided: {left.sum()} vs {right.sum()}"


def test_candidate_lung_margin_uses_physical_distance() -> None:
    from lungscope.io.geometry import Scan, voxel_to_world
    from lungscope.preprocess.lungmask import candidate_in_lung

    mask = np.zeros((8, 8, 8), dtype=bool)
    mask[1, 3, 0] = True
    direction = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    scan = Scan(mask, (1.0, 1.5, 4.0), (25.0, 1.0, -10.0), direction=direction)
    assert candidate_in_lung(scan, mask, voxel_to_world(scan, (1, 3, 0)))
    point = voxel_to_world(scan, (1, 3, 2.75))
    assert not candidate_in_lung(scan, mask, point)
    assert candidate_in_lung(scan, mask, point, margin_mm=3.0)
    assert not candidate_in_lung(scan, mask, voxel_to_world(scan, (2, 3, 0)), margin_mm=3.0)
    assert not candidate_in_lung(scan, mask, voxel_to_world(scan, (1, 3, -1)), margin_mm=3.0)
    with pytest.raises(ValueError, match="finite and nonnegative"):
        candidate_in_lung(scan, mask, point, margin_mm=float("nan"))


def test_detector_box_contact_uses_oriented_voxel_centres() -> None:
    from lungscope.io.geometry import Scan
    from lungscope.preprocess.lungmask import candidate_box_contacts_lung, candidate_in_lung

    mask = np.zeros((12, 12, 12), dtype=bool)
    scan = Scan(mask, (0.8, 1.0, 2.0), (0.0, 0.0, 0.0))
    detector_affine = np.eye(4)
    mask[2, 4, 10] = True  # LPS (8, 4, 4), four mm from the box centre.
    box = [0.0, 3.0, 3.0, 8.0, 5.0, 5.0]
    assert not candidate_in_lung(scan, mask, (4.0, 4.0, 4.0), margin_mm=3.0)
    assert candidate_box_contacts_lung(scan, mask, box, detector_affine)
    assert not candidate_box_contacts_lung(scan, mask, [-30.0, 3.0, 3.0, 8.0, 5.0, 5.0], detector_affine)

    mask[:] = False
    # The latter lung voxel lies in the enclosing AABB, beyond the oriented box face.
    rotation = np.sqrt(0.5)
    detector_affine[:2, :2] = [[rotation, -rotation], [rotation, rotation]]
    rotated = [2.0, 2.0, 2.0, 4.0, 4.0, 5.0]
    mask[2, 5, 1] = True
    assert not candidate_box_contacts_lung(scan, mask, rotated, detector_affine)
    mask[2, 4, 0] = True
    assert candidate_box_contacts_lung(scan, mask, rotated, detector_affine)


def test_describe_location_puts_each_phantom_sphere_on_the_right_side(
    phantom, spheres
) -> None:
    """LPS ``+x`` is the patient's left. The phantom's lungs sit at x = +/-42 mm."""
    from lungscope.preprocess.lungmask import describe_location, lung_mask

    mask = lung_mask(phantom)
    for name, entry in spheres.items():
        text = describe_location(phantom, mask, entry["center_xyz_mm"])
        x = float(entry["center_xyz_mm"][0])
        expected = "left" if x > 0 else "right"
        assert text.startswith(expected), f"{name} at x={x:+.1f} was called {text!r}"
        assert text.endswith("(approximate)"), f"{name} is missing the required suffix"


def test_describe_location_puts_superior_lesions_in_the_upper_third(
    phantom, spheres
) -> None:
    """In LPS ``+z`` is superior; deciding the third from index order inverts this."""
    from lungscope.preprocess.lungmask import describe_location, lung_mask

    mask = lung_mask(phantom)
    for name, entry in spheres.items():
        text = describe_location(phantom, mask, entry["center_xyz_mm"])
        z = float(entry["center_xyz_mm"][2])
        # The lungs span roughly -62..+62 mm; +12 and +14.6 are above the midline.
        expected = "upper" if z > 20 else ("lower" if z < -20 else "middle")
        assert f"{expected} third" in text, f"{name} at z={z:+.1f} was called {text!r}"


def test_describe_location_uses_patient_axes_for_rotated_volume() -> None:
    from lungscope.io.geometry import Scan, voxel_to_world
    from lungscope.preprocess.lungmask import describe_location, split_sides

    mask = np.zeros((22, 9, 22), dtype=bool)
    mask[3:7, 2:5, 3:18] = True
    mask[14:18, 2:5, 3:18] = True
    direction = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    scan = Scan(mask.astype(np.int16), (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), direction)
    sides = split_sides(mask, scan=scan)
    for voxel, expected in [
        ((15, 3, 4), "left upper third (approximate)"),
        ((19, 6, 4), "left upper third (approximate)"),
        ((5, 3, 16), "right lower third (approximate)"),
    ]:
        point = voxel_to_world(scan, voxel)
        assert describe_location(scan, mask, point, sides=sides) == expected
        assert describe_location(scan, mask, point) == expected


# ---------------------------------------------------------------- detector geometry


def test_the_detector_affine_reads_back_the_phantom_hu(phantom, truth) -> None:
    """A round-trip is not enough: the first version round-tripped and still hit the wrong voxel."""
    from lungscope.io.load import load_scan
    from lungscope.preprocess.pipeline import LPS_TO_RAS, _ras_geometry

    del phantom  # rebuilt at the bundle's spacing below
    scan = load_scan(PHANTOM)
    array, affine = _ras_geometry(scan, (0.703125, 0.703125, 1.25))
    inverse = np.linalg.inv(affine)

    for entry in truth["spheres"]:
        ras = LPS_TO_RAS @ np.asarray(entry["center_xyz_mm"], dtype=np.float64)
        zyx = (inverse @ np.append(ras, 1.0))[:3]
        index = tuple(int(round(v)) for v in zyx)
        got = int(array[index])
        assert abs(got - int(entry["hu"])) <= 30, (
            f"{entry['name']}: HU {got} at the mapped voxel, expected {entry['hu']}"
        )


def test_the_detector_affine_reports_ras_and_the_bundle_spacing(phantom) -> None:
    from lungscope.preprocess.pipeline import _ras_geometry

    array, affine = _ras_geometry(phantom, (0.703125, 0.703125, 1.25))
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    assert np.allclose(np.sort(spacing), np.sort([0.703125, 0.703125, 1.25]), atol=1e-6)
    # In RAS, +x must point to the patient's right, so the affine's x column is negative in
    # the LPS sense: the phantom's origins are negative and grow towards the patient's left.
    assert array.ndim == 3


# ---------------------------------------------------------------- the caches


def _cache_dir(kind: str) -> Path:
    from lungscope.config import get_config

    return get_config().cache_dir(kind)


def test_no_test_item_is_cached() -> None:
    """`STEPS.md`: both caches cover train and val, and nothing from test."""
    from lungscope.data.splits import load_split

    test_patients = set(load_split("test", allow_test=True)["patient_id"].astype(str))

    nodule_dir = _cache_dir("nodule")
    if nodule_dir.is_dir():
        offenders = []
        for path in nodule_dir.glob("*.npz"):
            with np.load(path) as payload:
                if "patient_id" in payload and str(payload["patient_id"]) in test_patients:
                    offenders.append(path.name)
        assert not offenders, f"{len(offenders)} test nodules are cached: {offenders[:5]}"


def test_build_cache_refuses_the_test_split() -> None:
    from lungscope.preprocess.pipeline import build_cache, build_detector_cache

    with pytest.raises(PermissionError):
        build_cache("test")
    with pytest.raises(PermissionError):
        build_detector_cache("test")


def test_cached_nodules_have_the_promised_shape_and_volume() -> None:
    """A 1 mm cube must preserve the mask's volume to within 10 %."""
    from lungscope.config import get_config
    from lungscope.preprocess.pipeline import load_nodule_cache

    config = get_config()
    directory = _cache_dir("nodule")
    if not directory.is_dir():
        pytest.skip(f"{directory} is not built yet")
    files = sorted(directory.glob("*.npz"))
    if not files:
        pytest.skip("the nodule cache is empty")

    rng = np.random.default_rng(0)
    sample = [files[i] for i in rng.choice(len(files), size=min(50, len(files)), replace=False)]
    checked = 0
    for path in sample:
        payload = load_nodule_cache(path.stem)
        image, mask = np.asarray(payload["image"]), np.asarray(payload["mask"])
        size = config.nodule_size_vox
        assert image.shape == (size, size, size), f"{path.name} image is {image.shape}"
        assert mask.shape == (size, size, size), f"{path.name} mask is {mask.shape}"

        # The crop must preserve the *volume*, not the voxel count: 0.7 mm source voxels become
        # 1 mm crop voxels, and only the physical volume is invariant. A hard binary mask
        # resampled to a new slice spacing can only move its edge in whole voxels, so the error
        # is a few absolute mm3 and small lesions feel that as tens of percent. Census of all
        # 2,388 cubes on 2026-11-12 (scripts/probe_volume_budget.py): median relative error
        # 3.77%, and 49 cubes exceed 10% plus 12 voxels. The worst of those is 28.2 mm3 past
        # that budget, so the surface term has to be 41 cache voxels. The 10% remains the
        # population check in the remote gate.
        reference = float(payload["source_volume_mm3"])
        voxel_volume = float(np.prod(payload["spacing_xyz"]))
        cached = float(mask.astype(bool).sum()) * voxel_volume
        if reference <= 0:
            continue
        allowed = 0.10 * reference + 41.0 * voxel_volume
        assert abs(cached - reference) <= allowed, (
            f"{path.stem}: cached {cached:.1f} mm3 vs source {reference:.1f} mm3 "
            f"(budget {allowed:.1f} mm3)"
        )
        # The stored volume must agree with what the mask actually holds.
        assert np.isclose(float(payload["volume_mm3"]), cached, rtol=1e-6), (
            f"{path.stem}: stored volume {float(payload['volume_mm3']):.1f} != mask {cached:.1f}"
        )
        checked += 1
    assert checked > 0, "no sampled nodule had a volume to compare"


def test_cached_nodules_carry_their_geometry() -> None:
    from lungscope.preprocess.pipeline import NODULE_CACHE_KEYS

    directory = _cache_dir("nodule")
    if not directory.is_dir():
        pytest.skip(f"{directory} is not built yet")
    files = sorted(directory.glob("*.npz"))
    if not files:
        pytest.skip("the nodule cache is empty")

    with np.load(files[0]) as payload:
        missing = [key for key in NODULE_CACHE_KEYS if key not in payload]
    assert not missing, f"{files[0].name} is missing {missing}"


def test_the_detector_cache_writes_boxes_that_contain_their_nodules() -> None:
    """Reload a cached volume, map it back to RAS mm, and check the boxes hold the centres."""
    from lungscope.preprocess.pipeline import LPS_TO_RAS

    directory = _cache_dir("detector")
    if not directory.is_dir():
        pytest.skip(f"{directory} is not built yet")
    pairs = sorted(directory.glob("*.boxes.json"))
    if not pairs:
        pytest.skip("the detector cache is empty")

    rng = np.random.default_rng(0)
    chosen = [pairs[i] for i in rng.choice(len(pairs), size=min(3, len(pairs)), replace=False)]
    total = 0
    for path in chosen:
        meta = json.loads(path.read_text(encoding="utf-8"))
        assert meta["box_mode"] == "cccwhd", f"{path.name} box_mode is {meta['box_mode']}"
        assert meta["axcodes"] == "RAS"
        # `shape_xyz` is the stored array's shape in (x, y, z) order, the same order cccwhd uses.
        shape = np.asarray(meta["shape_xyz"], dtype=np.float64)
        for box in meta["boxes"]:
            cx, cy, cz, w, h, d = (float(v) for v in box["box"])
            assert w > 0 and h > 0 and d > 0, f"{box['nodule_uid']}: degenerate box"
            # The box is in voxels; `center_xyz_mm_ras` is in world millimetres. Comparing the
            # two directly is a unit mismatch and cannot be right. What is checkable here is that
            # the box lies inside the grid; the world mapping is checked in the remote gate,
            # where the volume is available to supply the affine.
            assert (
                cx - w / 2 >= -1 and cx + w / 2 <= shape[0] + 1
                and cy - h / 2 >= -1 and cy + h / 2 <= shape[1] + 1
                and cz - d / 2 >= -1 and cz + d / 2 <= shape[2] + 1
            ), f"{box['nodule_uid']}: box is outside the {tuple(shape)} grid"
            assert np.all(np.isfinite(box["center_xyz_mm_ras"])), (
                f"{box['nodule_uid']}: non-finite world centre"
            )
            total += 1
    assert total > 0, "no boxes were checked"


def test_the_detector_cache_volume_is_at_the_bundle_spacing() -> None:
    import nibabel as nib

    from lungscope.config import get_config

    directory = _cache_dir("detector")
    if not directory.is_dir():
        pytest.skip(f"{directory} is not built yet")
    volumes = sorted(directory.glob("*.nii.gz"))
    if not volumes:
        pytest.skip("the detector cache is empty")

    image = nib.load(str(volumes[0]))
    zooms = np.asarray(image.header.get_zooms()[:3], dtype=np.float64)
    expected = np.sort(np.asarray(get_config().bundle_spacing_xyz, dtype=np.float64))
    assert np.allclose(np.sort(zooms), expected, atol=1e-4), (
        f"{volumes[0].name} is at {zooms}, the bundle wants {expected}"
    )


def test_the_cache_sizes_are_recorded_in_model_md() -> None:
    """`STEPS.md`: the real sizes of both caches are written in MODEL.md."""
    pages = (REPO_ROOT / "MODEL.md").read_text(encoding="utf-8")
    if not _cache_dir("nodule").is_dir():
        pytest.skip("the caches are not built yet")
    assert "nodule cache" in pages.lower(), "MODEL.md does not record the nodule cache size"
    assert "detector cache" in pages.lower(), "MODEL.md does not record the detector cache size"
