"""Step 07 gate: position, diameter and volume from a mask, by geometry only.

The rule the gate enforces is `ARCHITECTURE.md` §4: the measurement engine owns no geometry
of its own. It is handed a mask and the grid the mask lives on, and every number comes back in
world millimetres. The tests therefore come in two kinds:

* **analytic masks** whose true centre, diameter and volume are known exactly, including ones
  built at a spacing other than 1 mm -- the silent bug §4 warns about reports 10 mm for a
  lesion that is 7 mm wide;
* **the phantom's own masks**, built from `truth.json`, which is the only ground truth in the
  repo that also records a *realised* voxel volume: voxelisation makes the nominal sphere
  volume wrong by a percent or two, so the comparison is against what the grid actually holds.

Two construction details decide whether a test means anything:

* a Feret diameter of a **square** is its diagonal, so every diameter test uses a disc or an
  ellipsoid, never a box;
* a **disc in index space** (``(y - cy)^2 + (x - cx)^2 <= r^2``) has a known width in *voxels*,
  which is what a spacing test needs: 10 voxels across at 0.7 mm is 7 mm, and the same array at
  2 mm is 20 mm. Building in world space instead would make the expected number depend on the
  same rounding the test is trying to catch.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
PHANTOM = REPO_ROOT / "data" / "fixtures" / "phantom"

MEASUREMENT_KEYS = {
    "position_mm",
    "diameter_long_mm",
    "diameter_short_mm",
    "diameter_mean_mm",
    "volume_mm3",
    "bbox_mm",
}


# ---------------------------------------------------------------- fixtures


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


# ---------------------------------------------------------------- helpers


def _scan(shape_zyx=(24, 24, 24), spacing_xyz=(1.0, 1.0, 1.0), origin_xyz=(0.0, 0.0, 0.0),
          direction=None):
    from lungscope.io.geometry import Scan

    return Scan(
        array=np.zeros(shape_zyx, dtype=np.int16),
        spacing_xyz=spacing_xyz,
        origin_xyz=origin_xyz,
        **({} if direction is None else {"direction": direction}),
    )


def _ellipsoid_mask(geometry, radii_mm, center_xyz=None) -> np.ndarray:
    """``sum(((p - c) / r) ** 2) <= 1`` sampled on ``geometry``'s grid, in world millimetres.

    Built through ``voxel_to_world_many``, so it works at any spacing and on a ``Roi`` as well
    as a ``Scan``, and the mask is the set of *voxels whose centres* fall inside. That is the
    same convention the phantom's own masks were built with.
    """
    from lungscope.io.geometry import voxel_to_world, voxel_to_world_many, world_to_voxel_many

    shape = np.asarray(geometry.shape_zyx)
    radii = np.asarray(radii_mm, dtype=np.float64)
    center = (
        np.asarray(voxel_to_world(geometry, (shape - 1) / 2.0), dtype=np.float64)
        if center_xyz is None
        else np.asarray(center_xyz, dtype=np.float64)
    )

    corners = np.array(
        [
            center + np.array([sx * radii[0], sy * radii[1], sz * radii[2]])
            for sx in (-1.0, 1.0)
            for sy in (-1.0, 1.0)
            for sz in (-1.0, 1.0)
        ],
        dtype=np.float64,
    )
    corner_zyx = world_to_voxel_many(geometry, corners)
    low = np.maximum(np.floor(corner_zyx.min(axis=0)).astype(int) - 1, 0)
    high = np.minimum(np.ceil(corner_zyx.max(axis=0)).astype(int) + 1, shape - 1)

    grid = np.stack(
        np.meshgrid(*[np.arange(lo, hi + 1) for lo, hi in zip(low, high)], indexing="ij"),
        axis=-1,
    ).reshape(-1, 3).astype(np.float64)
    world = voxel_to_world_many(geometry, grid)
    inside = np.sum(((world - center) / radii) ** 2, axis=1) <= 1.0

    mask = np.zeros(tuple(int(v) for v in shape), dtype=bool)
    mask[tuple(grid[inside].astype(int).T)] = True
    return mask


def _sphere_mask(geometry, center_xyz, radius_mm) -> np.ndarray:
    return _ellipsoid_mask(geometry, (radius_mm,) * 3, center_xyz)


def _index_disc(shape_zyx, center_zyx, radius_vox: float, half_thickness_vox: float = 1.0):
    """A disc in **index** units: ``(y - cy)^2 + (x - cx)^2 <= r^2``, extruded along ``z``.

    A half-integer centre with ``radius_vox = 5.0`` spans exactly 10 voxels (11..20), which is
    what turns "10 voxels at 0.7 mm" into an unambiguous 10 in the test.
    """
    gz, gy, gx = np.meshgrid(
        np.arange(shape_zyx[0]), np.arange(shape_zyx[1]), np.arange(shape_zyx[2]), indexing="ij"
    )
    cz, cy, cx = (float(v) for v in center_zyx)
    radial = (gy - cy) ** 2 + (gx - cx) ** 2
    return (radial <= radius_vox**2) & (np.abs(gz - cz) <= half_thickness_vox)


def _index_sphere(shape_zyx, center_zyx, radius_vox: float) -> np.ndarray:
    gz, gy, gx = np.meshgrid(
        np.arange(shape_zyx[0]), np.arange(shape_zyx[1]), np.arange(shape_zyx[2]), indexing="ij"
    )
    cz, cy, cx = center_zyx
    return (gz - cz) ** 2 + (gy - cy) ** 2 + (gx - cx) ** 2 <= radius_vox**2


# ---------------------------------------------------------------- contract


def test_the_result_has_exactly_the_documented_keys() -> None:
    from lungscope.measure import MEASUREMENT_KEYS as EXPORTED
    from lungscope.measure import measure_nodule

    assert set(EXPORTED) == MEASUREMENT_KEYS

    geometry = _scan()
    mask = _index_sphere(geometry.shape_zyx, (12, 12, 12), 4)
    result = measure_nodule(mask, geometry)

    assert result is not None
    assert set(result) == MEASUREMENT_KEYS
    assert len(result["position_mm"]) == 3
    assert all(isinstance(value, float) for value in result["position_mm"])
    assert isinstance(result["diameter_mean_mm"], float)
    assert isinstance(result["volume_mm3"], float)
    lower, upper = result["bbox_mm"]
    assert len(lower) == 3 and len(upper) == 3


def test_an_empty_mask_returns_none() -> None:
    from lungscope.measure import measure_nodule

    geometry = _scan()
    assert measure_nodule(np.zeros(geometry.shape_zyx, dtype=bool), geometry) is None
    assert measure_nodule(np.zeros(geometry.shape_zyx, dtype=np.uint8), geometry) is None
    assert measure_nodule(np.zeros(geometry.shape_zyx, dtype=np.int16), geometry) is None
    assert measure_nodule(np.zeros((0, 0, 0), dtype=bool), geometry) is None


def test_a_mask_on_the_wrong_grid_is_rejected() -> None:
    """A shape mismatch means the millimetres belong to another grid: refuse, do not guess."""
    from lungscope.measure import measure_nodule

    geometry = _scan(shape_zyx=(24, 24, 24))
    with pytest.raises(ValueError):
        measure_nodule(np.ones((12, 12, 12), dtype=bool), geometry)


def test_the_position_is_the_centroid_through_voxel_to_world() -> None:
    """§4: the centroid must be mapped by the geometry module, not by local arithmetic."""
    from lungscope.io.geometry import voxel_to_world
    from lungscope.measure import measure_nodule

    geometry = _scan(shape_zyx=(20, 20, 20), spacing_xyz=(0.8, 0.9, 1.4),
                     origin_xyz=(-15.0, 4.5, -7.25))
    mask = np.zeros(geometry.shape_zyx, dtype=bool)
    mask[4:9, 6:14, 3:11] = True

    result = measure_nodule(mask, geometry)
    assert result is not None
    centroid_zyx = np.argwhere(mask).mean(axis=0)
    expected = np.asarray(voxel_to_world(geometry, centroid_zyx), dtype=np.float64)
    assert np.allclose(np.asarray(result["position_mm"]), expected, atol=1e-9)


# ---------------------------------------------------------------- phantom truth
#
# `STEPS.md`: the 8 mm and 12 mm spheres give `diameter_mean_mm` within 1.0 mm and volume
# within 10 %; centre within 0.7 mm of truth.

PHANTOM_GATE_SPHERES = ("solid_8mm", "ground_glass_12mm")


@pytest.mark.parametrize("name", PHANTOM_GATE_SPHERES)
def test_phantom_sphere_diameter_is_within_one_millimetre(phantom, spheres, name) -> None:
    from lungscope.measure import measure_nodule

    entry = spheres[name]
    mask = _sphere_mask(phantom, entry["center_xyz_mm"], entry["radius_mm"])
    result = measure_nodule(mask, phantom)

    assert result is not None
    error = abs(result["diameter_mean_mm"] - entry["diameter_mm"])
    assert error <= 1.0, (
        f"{name}: measured {result['diameter_mean_mm']:.2f} mm "
        f"(long {result['diameter_long_mm']:.2f}, short {result['diameter_short_mm']:.2f}), "
        f"truth {entry['diameter_mm']:.2f} mm, error {error:.2f} mm"
    )


@pytest.mark.parametrize("name", PHANTOM_GATE_SPHERES)
def test_phantom_sphere_volume_is_within_ten_percent(phantom, spheres, name) -> None:
    from lungscope.measure import measure_nodule

    entry = spheres[name]
    mask = _sphere_mask(phantom, entry["center_xyz_mm"], entry["radius_mm"])
    result = measure_nodule(mask, phantom)

    assert result is not None
    expected = float(entry["realised_volume_mm3"])
    relative = abs(result["volume_mm3"] - expected) / expected
    assert relative <= 0.10, (
        f"{name}: measured {result['volume_mm3']:.1f} mm3, "
        f"realised truth {expected:.1f} mm3, relative error {relative:.1%}"
    )


@pytest.mark.parametrize("name", PHANTOM_GATE_SPHERES)
def test_phantom_sphere_centre_is_within_0_7_mm(phantom, spheres, name) -> None:
    from lungscope.measure import measure_nodule

    entry = spheres[name]
    mask = _sphere_mask(phantom, entry["center_xyz_mm"], entry["radius_mm"])
    result = measure_nodule(mask, phantom)

    assert result is not None
    offset = np.linalg.norm(
        np.asarray(result["position_mm"]) - np.asarray(entry["center_xyz_mm"], dtype=np.float64)
    )
    assert offset <= 0.7, (
        f"{name}: measured centre {result['position_mm']} vs truth {entry['center_xyz_mm']}, "
        f"offset {offset:.2f} mm"
    )


def test_phantom_volume_uses_the_real_voxel_volume_not_one_mm3(phantom, spheres) -> None:
    """0.7 x 0.7 x 1.25 = 0.6125 mm3 per voxel; assuming 1 mm3 would be 63 % too high."""
    from lungscope.measure import measure_nodule

    entry = spheres["solid_8mm"]
    mask = _sphere_mask(phantom, entry["center_xyz_mm"], entry["radius_mm"])
    result = measure_nodule(mask, phantom)

    assert result is not None
    voxels = int(np.count_nonzero(mask))
    voxel_volume = float(np.prod(phantom.spacing_xyz))
    assert np.isclose(result["volume_mm3"], voxels * voxel_volume), (
        f"{result['volume_mm3']} != {voxels} x {voxel_volume}"
    )
    assert result["volume_mm3"] < 0.75 * voxels, "the volume was computed at 1 mm3 per voxel"


def test_phantom_bbox_contains_the_centroid_and_the_true_centre(phantom, spheres) -> None:
    from lungscope.measure import measure_nodule

    entry = spheres["solid_8mm"]
    mask = _sphere_mask(phantom, entry["center_xyz_mm"], entry["radius_mm"])
    result = measure_nodule(mask, phantom)

    assert result is not None
    lower, upper = result["bbox_mm"]
    for point, label in (
        (result["position_mm"], "centroid"),
        (entry["center_xyz_mm"], "truth centre"),
    ):
        values = np.asarray(point, dtype=np.float64)
        assert np.all(values >= np.asarray(lower) - 1e-6), f"{label} below the bbox"
        assert np.all(values <= np.asarray(upper) + 1e-6), f"{label} above the bbox"


# ---------------------------------------------------------------- shapes


def test_a_10_by_6_by_6_mm_ellipsoid_gives_long_10_and_short_6() -> None:
    """`STEPS.md`: long ~= 10 and short ~= 6, each within 1.0 mm.

    Semi-axes (x, y, z) = (5, 3, 3) mm, so the widest slice is a 10 x 6 mm ellipse. Run at two
    in-plane spacings: the answer must not move when the grid does.
    """
    from lungscope.measure import measure_nodule

    for spacing in ((1.0, 1.0, 1.0), (0.7, 0.7, 1.0)):
        geometry = _scan(
            shape_zyx=(24, 24, 24), spacing_xyz=spacing, origin_xyz=(-11.5, -11.5, -11.5)
        )
        mask = _ellipsoid_mask(geometry, (5.0, 3.0, 3.0))
        result = measure_nodule(mask, geometry)

        assert result is not None
        assert abs(result["diameter_long_mm"] - 10.0) <= 1.0, (
            f"spacing {spacing}: long {result['diameter_long_mm']:.2f} mm, expected ~10"
        )
        assert abs(result["diameter_short_mm"] - 6.0) <= 1.0, (
            f"spacing {spacing}: short {result['diameter_short_mm']:.2f} mm, expected ~6"
        )
        assert result["diameter_long_mm"] >= result["diameter_short_mm"], "long and short swapped"
        assert np.isclose(
            result["diameter_mean_mm"],
            (result["diameter_long_mm"] + result["diameter_short_mm"]) / 2.0,
        )


def test_the_diameter_respects_non_unit_spacing() -> None:
    """The silent §4 bug: 10 voxels at 0.7 mm is 7 mm, not 10 mm.

    The *same mask array* is measured on three grids. A spacing-blind implementation returns
    the same number three times; this one must scale by the in-plane spacing. The tolerance is
    one voxel, because the 0.5-level contour that measures the lesion's surface sits up to half
    a voxel outside the outermost voxel centre on each side. Measured: 7.44, 10.63 and 21.26 mm
    for 10 voxels across.
    """
    from lungscope.measure import measure_nodule

    shape = (6, 32, 32)
    mask = _index_disc(shape, (3, 15.5, 15.5), 5.0)  # 10 voxels across in y and x
    indices = np.argwhere(mask)
    span_y = int(np.ptp(indices[:, 1])) + 1
    span_x = int(np.ptp(indices[:, 2])) + 1
    assert span_y == span_x == 10, f"the disc is {span_y}x{span_x} voxels; the test is meaningless"

    measured = {}
    for spacing in ((0.7, 0.7, 1.25), (1.0, 1.0, 1.0), (2.0, 2.0, 1.0)):
        geometry = _scan(shape_zyx=shape, spacing_xyz=spacing)
        result = measure_nodule(mask, geometry)
        assert result is not None
        expected = span_x * spacing[0]
        assert abs(result["diameter_long_mm"] - expected) <= spacing[0], (
            f"spacing {spacing}: long {result['diameter_long_mm']:.2f} mm, expected ~{expected} mm"
        )
        assert abs(result["diameter_short_mm"] - span_y * spacing[1]) <= spacing[1]
        # The reported number must not be a voxel count in disguise.
        assert not np.isclose(result["diameter_long_mm"], float(span_x)) or spacing[0] == 1.0
        # Volume carries the same spacing, including the z term.
        assert np.isclose(
            result["volume_mm3"],
            int(mask.sum()) * spacing[0] * spacing[1] * spacing[2],
        ), f"spacing {spacing}: volume {result['volume_mm3']}"
        measured[spacing[0]] = result["diameter_long_mm"]

    # Doubling the in-plane spacing doubles the reported diameter: that is linearity, which a
    # spacing-blind or single-axis implementation cannot fake.
    assert np.isclose(measured[2.0], 2.0 * measured[1.0], rtol=1e-6)
    assert np.isclose(measured[0.7], 0.7 * measured[1.0], rtol=1e-6)


def test_an_anisotropic_spacing_is_applied_per_axis() -> None:
    """1 mm in x, 0.5 mm in y: a 10-voxel disc is 10.6 mm by 5.3 mm, not a circle of 10."""
    from lungscope.measure import measure_nodule

    shape = (6, 32, 32)
    mask = _index_disc(shape, (3, 15.5, 15.5), 5.0)
    indices = np.argwhere(mask)
    span_y = int(np.ptp(indices[:, 1])) + 1
    span_x = int(np.ptp(indices[:, 2])) + 1

    geometry = _scan(shape_zyx=shape, spacing_xyz=(1.0, 0.5, 1.0))
    result = measure_nodule(mask, geometry)
    assert result is not None
    assert abs(result["diameter_long_mm"] - span_x * 1.0) <= 1.0, (
        f"long {result['diameter_long_mm']:.2f} mm, expected ~{span_x} voxels x 1.0 mm"
    )
    assert abs(result["diameter_short_mm"] - span_y * 0.5) <= 0.5, (
        f"short {result['diameter_short_mm']:.2f} mm, expected ~{span_y} voxels x 0.5 mm"
    )
    assert result["diameter_long_mm"] > 1.5 * result["diameter_short_mm"], (
        "the two axes were given the same spacing"
    )
    assert np.isclose(result["volume_mm3"], int(mask.sum()) * 1.0 * 0.5 * 1.0)


# ---------------------------------------------------------------- components


def test_two_blobs_measure_the_larger_one_only() -> None:
    """`STEPS.md`: a mask with two blobs measures the larger. The union would be wrong twice.

    The small blob sits 30 mm away in ``z``, so a union measurement would also drag the centre
    and the bounding box into the empty space between them.
    """
    from lungscope.measure import measure_nodule

    shape = (52, 32, 32)
    big = _index_sphere(shape, (10, 16, 16), 6)
    small = _index_sphere(shape, (40, 16, 16), 3)
    mask = big | small
    assert big.any() and small.any()
    assert big.sum() > small.sum()
    assert not (big & small).any(), "the two blobs must not touch"

    geometry = _scan(shape_zyx=shape)
    result = measure_nodule(mask, geometry)
    assert result is not None

    assert np.isclose(result["volume_mm3"], float(big.sum())), (
        f"volume {result['volume_mm3']:.0f} mm3 is neither the big blob ({big.sum()}) "
        f"nor the union ({mask.sum()})"
    )
    x, y, z = result["position_mm"]
    assert abs(x - 16.0) <= 0.5 and abs(y - 16.0) <= 0.5
    assert abs(z - 10.0) <= 0.5, f"centre z {z:.2f} mm; the union centroid would be ~27 mm"
    lower, upper = result["bbox_mm"]
    assert upper[2] < 20.0, f"bbox upper z {upper[2]:.1f} mm reaches the small blob"
    assert np.isclose(result["bbox_mm"][0][2], 10.0 - 6.0), "bbox is not the big blob's"


def test_a_two_piece_cross_section_measures_one_piece_not_the_gap() -> None:
    """A 26-connected lesion can have a two-piece cross-section on its widest slice.

    The two halves are joined only through a thin path in the slice above, so the mask is one
    component but its widest slice is two separate blocks. Measuring across both would report
    the empty gap between them as lesion and roughly triple the diameter.
    """
    from lungscope.measure import measure_nodule

    shape = (9, 24, 24)
    mask = np.zeros(shape, dtype=bool)
    mask[3, 6:12, 3:9] = True  # left half: 36 voxels
    mask[3, 6:12, 15:21] = True  # right half: 36 voxels, a 6-voxel gap between them
    mask[4, 6, 3:16] = True  # thin bridge in the slice above, 13 voxels

    result = measure_nodule(mask, _scan(shape_zyx=shape))
    assert result is not None

    # One half is 6 voxels across, so the diameter is about 6 mm, never 18 mm across the gap.
    assert result["diameter_long_mm"] <= 8.0, (
        f"long {result['diameter_long_mm']:.2f} mm spans the empty gap between the halves"
    )
    # Volume counts the whole component: both halves and the bridge.
    assert np.isclose(result["volume_mm3"], float(mask.sum()))
    assert result["volume_mm3"] > 72.0, "the two halves were not both counted"


def test_a_lone_single_voxel_is_measured_not_dropped() -> None:
    from lungscope.measure import measure_nodule

    geometry = _scan(shape_zyx=(8, 8, 8), spacing_xyz=(0.5, 0.5, 2.0))
    mask = np.zeros(geometry.shape_zyx, dtype=bool)
    mask[3, 4, 5] = True

    result = measure_nodule(mask, geometry)
    assert result is not None
    assert np.isclose(result["volume_mm3"], 0.5 * 0.5 * 2.0)
    assert all(np.isfinite(result["position_mm"]))
    assert result["diameter_long_mm"] >= 0.0


def test_diagonally_touching_voxels_are_one_component() -> None:
    """26-connectivity is the documented choice: corner contact keeps a lesion whole."""
    from lungscope.measure import measure_nodule

    geometry = _scan(shape_zyx=(12, 12, 12))
    mask = np.zeros(geometry.shape_zyx, dtype=bool)
    mask[4, 4, 4] = True
    mask[5, 5, 5] = True  # corner contact only

    result = measure_nodule(mask, geometry)
    assert result is not None
    assert np.isclose(result["volume_mm3"], 2.0), "the corner neighbour was treated as separate"


# ---------------------------------------------------------------- geometry types


def test_a_roi_is_measured_in_the_source_scan_frame(phantom, spheres) -> None:
    """`Roi` and `Scan` both work; the ROI's own origin puts the result back on the patient."""
    from lungscope.io.geometry import crop_roi
    from lungscope.measure import measure_nodule

    entry = spheres["solid_8mm"]
    roi = crop_roi(phantom, entry["center_xyz_mm"], 32, (1.0, 1.0, 1.0))
    inside = _sphere_mask(roi, entry["center_xyz_mm"], entry["radius_mm"])
    assert inside.any(), "the sphere did not land on the ROI grid"

    result = measure_nodule(inside, roi)
    assert result is not None

    offset = np.linalg.norm(
        np.asarray(result["position_mm"]) - np.asarray(entry["center_xyz_mm"], dtype=np.float64)
    )
    assert offset <= 0.7, f"ROI centre offset {offset:.2f} mm from the truth centre"
    assert abs(result["diameter_mean_mm"] - entry["diameter_mm"]) <= 1.0
    # A 1 mm ROI: volume is voxel count x 1 mm3.
    assert np.isclose(result["volume_mm3"], float(np.count_nonzero(inside)))


def test_the_same_mask_gives_the_same_answer_through_scan_and_roi() -> None:
    """`Roi.as_scan` must not change the measurement at the documented crop spacing.

    1 mm isotropic is what step 06's nodule cache and the segmenter crop use, so it is the case
    the pipeline actually measures. See the anisotropic test below.
    """
    from lungscope.io.geometry import Roi, voxel_to_world
    from lungscope.measure import measure_nodule

    array = np.zeros((20, 20, 20), dtype=np.int16)
    roi = Roi(
        array=array,
        spacing_xyz=(1.0, 1.0, 1.0),
        origin_xyz=(-12.0, 7.5, -3.25),
        direction=np.eye(3),
        center_zyx=(9.5, 9.5, 9.5),
    )
    centre = np.asarray(voxel_to_world(roi, (9.5, 9.5, 9.5)), dtype=np.float64)
    mask = _sphere_mask(roi, centre, 5.0)
    assert mask.any(), "the sphere did not land on the ROI grid"

    from_roi = measure_nodule(mask, roi)
    from_scan = measure_nodule(mask, roi.as_scan())
    assert from_roi is not None and from_scan is not None
    for key in ("position_mm", "volume_mm3", "diameter_long_mm", "diameter_short_mm", "bbox_mm"):
        assert np.allclose(from_roi[key], from_scan[key]), f"{key} differs between Roi and Scan"


@pytest.mark.xfail(
    strict=True,
    reason=(
        "io.geometry._affine_of(roi) applies direction @ diag(spacing_zyx) without "
        "FLIP_ZYX_TO_XYZ, while Scan.affine applies it. A ROI's z index therefore moves along "
        "world x and its x index along world z. Invisible while a mask's centroid lies on the "
        "grid diagonal (9.5, 9.5, 9.5), which is why every existing gate passes. Step 07 does "
        "not own io/geometry.py; reported to the parent. Remove this marker when it is fixed."
    ),
)
def test_a_roi_and_its_scan_agree_for_an_off_diagonal_lesion() -> None:
    """A ROI must measure the same as its ``as_scan`` for any lesion, not just a centred one.

    ``strict=True`` so the day the geometry is fixed this test *fails* as an unexpected pass
    and forces the marker to be removed rather than silently rotting.
    """
    from lungscope.io.geometry import Roi, voxel_to_world
    from lungscope.measure import measure_nodule

    for spacing, offset in (
        ((1.0, 1.0, 1.0), (3.0, -4.0, 2.0)),
        ((0.8, 0.9, 1.4), (2.4, -3.6, 1.4)),
    ):
        roi = Roi(
            array=np.zeros((20, 20, 20), dtype=np.int16),
            spacing_xyz=spacing,
            origin_xyz=(-12.0, 7.5, -3.25),
            direction=np.eye(3),
            center_zyx=(9.5, 9.5, 9.5),
        )
        centre = np.asarray(voxel_to_world(roi, (9.5, 9.5, 9.5)), dtype=np.float64) + offset
        mask = _sphere_mask(roi, centre, 3.0)
        assert mask.any()

        from_roi = measure_nodule(mask, roi)
        from_scan = measure_nodule(mask, roi.as_scan())
        assert from_roi is not None and from_scan is not None
        assert np.allclose(from_roi["position_mm"], from_scan["position_mm"]), (
            f"spacing {spacing}: ROI {from_roi['position_mm']} vs Scan {from_scan['position_mm']}"
        )


def test_a_roi_volume_uses_its_own_spacing() -> None:
    """`Roi` has no ``voxel_volume_mm3``; the volume must still come from its spacing."""
    from lungscope.io.geometry import Roi
    from lungscope.measure import measure_nodule

    roi = Roi(
        array=np.zeros((16, 16, 16), dtype=np.int16),
        spacing_xyz=(2.0, 3.0, 4.0),
        origin_xyz=(0.0, 0.0, 0.0),
        direction=np.eye(3),
        center_zyx=(7.5, 7.5, 7.5),
    )
    mask = _index_sphere(roi.shape_zyx, (7, 7, 7), 3)
    result = measure_nodule(mask, roi)
    assert result is not None
    assert np.isclose(result["volume_mm3"], int(mask.sum()) * 2.0 * 3.0 * 4.0)


def test_a_rotated_direction_is_honoured() -> None:
    """A 90-degree rotation of the index axes reorients the extent but not its size."""
    from lungscope.measure import measure_nodule

    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    shape = (10, 24, 24)
    mask = _index_disc(shape, (4, 11.5, 11.5), 5.0)  # 11 voxels across

    identity = measure_nodule(mask, _scan(shape_zyx=shape))
    rotated = measure_nodule(mask, _scan(shape_zyx=shape, direction=rotation))
    assert identity is not None and rotated is not None

    for key in ("diameter_long_mm", "diameter_short_mm", "volume_mm3"):
        assert np.isclose(identity[key], rotated[key]), f"{key} changed under rotation"

    # The centroid really moves: the rotation maps index y onto world -y.
    assert np.allclose(identity["position_mm"][:2], (11.5, 11.5), atol=1e-6)
    assert np.allclose(rotated["position_mm"][:2], (-11.5, 11.5), atol=1e-6)
