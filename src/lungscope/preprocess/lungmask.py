"""Lung segmentation by threshold and connectivity, and the location text it enables.

`ARCHITECTURE.md` §4 fixes the wording: left/right comes from the lung mask, upper/middle/lower
third from the lung's z-extent, and the sentence always ends ``(approximate)``. It is **not** a
lobe label, and nothing in the UI may present it as one.

This is a classical segmenter on purpose. A learned one would be better and much slower, and
the only two consumers are the location string and dropping detections outside the lungs.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from itertools import product

from lungscope.config import get_config

#: Which lung a point is on. "centre" is the mediastinum: between the lungs, not in either.
SIDE_LEFT = "left"
SIDE_RIGHT = "right"
SIDE_CENTRE = "centre"

THIRD_UPPER = "upper"
THIRD_MIDDLE = "middle"
THIRD_LOWER = "lower"


@dataclass(frozen=True)
class LungMaskParameters:
    lung_threshold_hu: float = -320.0
    min_component_share: float = 0.01
    max_hole_share: float = 0.20
    opening_iters: int = 2


def candidate_in_lung(scan, mask: np.ndarray, centre_xyz, *, margin_mm: float = 0.0) -> bool:
    """Keep in-volume centres in the lung or within the stated distance of a lung voxel centre."""
    from lungscope.io.geometry import world_to_voxel

    if not np.isfinite(margin_mm) or margin_mm < 0:
        raise ValueError("lung candidate margin must be finite and nonnegative")
    voxel = np.asarray(world_to_voxel(scan, centre_xyz))
    index = np.rint(voxel).astype(int)
    shape = np.asarray(mask.shape)
    if ((index < 0) | (index >= shape)).any():
        return False
    if mask[tuple(index)]:
        return True
    if margin_mm == 0:
        return False

    # Bound the search by projecting a world-space sphere onto the index axes.
    linear = scan.affine[:3, :3]
    reach = margin_mm * np.linalg.norm(np.linalg.inv(linear), axis=1)
    lower = np.maximum(np.floor(voxel - reach).astype(int), 0)
    upper = np.minimum(np.ceil(voxel + reach).astype(int) + 1, shape)
    region = tuple(slice(start, stop) for start, stop in zip(lower, upper))
    offsets_mm = (np.argwhere(mask[region]) + lower - voxel) @ linear.T
    return bool((np.square(offsets_mm).sum(axis=1) <= margin_mm ** 2).any())


def candidate_box_contacts_lung(scan, mask: np.ndarray, box_voxel_xyz, box_lps_affine) -> bool:
    """Find lung voxel centres in the detector's oriented box, with its centre inside the scan."""
    bounds = np.asarray(box_voxel_xyz, dtype=np.float64).reshape(2, 3)
    if not np.isfinite(bounds).all() or np.any(bounds[0] >= bounds[1]):
        return False
    to_native = np.linalg.solve(scan.affine, np.asarray(box_lps_affine, dtype=np.float64))
    native_linear, native_offset = to_native[:3, :3], to_native[:3, 3]
    native_centre = np.rint(native_linear @ bounds.mean(axis=0) + native_offset).astype(int)
    shape = np.asarray(mask.shape)
    if ((native_centre < 0) | (native_centre >= shape)).any():
        return False

    corners = np.asarray(list(product(*bounds.T))) @ native_linear.T + native_offset
    lo = np.maximum(np.floor(corners.min(axis=0)).astype(int), 0)
    hi = np.minimum(np.ceil(corners.max(axis=0)).astype(int) + 1, shape)
    region = tuple(slice(start, stop) for start, stop in zip(lo, hi))
    full_indices = np.argwhere(mask[region]) + lo
    from_native = np.linalg.inv(to_native)
    detector_points = full_indices @ from_native[:3, :3].T + from_native[:3, 3]
    inside = (detector_points >= bounds[0] - 1e-8) & (detector_points <= bounds[1] + 1e-8)
    return bool(inside.all(axis=1).any())


def lung_mask(scan, *, config=None) -> np.ndarray:
    """A boolean ``(Z, Y, X)`` mask of both lungs.

    Steps, each of which exists because skipping it fails on real data:

    1. threshold at the configured HU (lungs are air, well below soft tissue);
    2. remove external air within each slice, then reject tiny 3D components;
    3. fill holes so vessels inside a lung do not appear as "not lung";
    4. open lightly, because the two lungs touch at the anterior junction and would otherwise
       merge into one component -- and then ``describe_location`` could never say "left" or
       "right" reliably.

    Returns ``bool``, same shape as ``scan.array``.
    """
    from scipy import ndimage

    config = get_config() if config is None else config
    array = np.asarray(scan.array)
    if not np.isfinite(array).all():
        array = np.nan_to_num(array, nan=config.lung_threshold_hu - 1.0)

    air = array < config.lung_threshold_hu
    if not air.any():
        return np.zeros(array.shape, dtype=bool)

    # A lung can reach the first or last acquired slice. Exterior air can also touch it
    # in one slice. Removing the entire edge-connected 3D component discards the lung.
    for layer in air:
        layer &= ndimage.binary_fill_holes(~layer)

    labels, count = ndimage.label(air)
    if count > 1:
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        keep = sizes >= config.min_component_share * sizes.max()
        keep[0] = False
        lungs = keep[labels]
    else:
        lungs = air

    # Fill internal holes (vessels, airways) but not the whole chest: a hole larger than the
    # configured share of the image is a body cavity, not a vessel.
    lungs = _fill_small_holes(lungs, config.max_hole_share)

    if config.opening_iters > 0:
        lungs = ndimage.binary_opening(
            lungs, iterations=config.opening_iters, structure=np.ones((3, 3, 3), dtype=bool)
        )
    return lungs.astype(bool)


def _fill_small_holes(mask: np.ndarray, max_share: float) -> np.ndarray:
    """Fill holes whose volume is at most ``max_share`` of the image."""
    from scipy import ndimage

    filled = ndimage.binary_fill_holes(mask)
    holes = filled & ~mask
    if not holes.any():
        return mask

    labels, count = ndimage.label(holes)
    if count == 0:
        return mask
    sizes = np.bincount(labels.ravel())
    limit = max_share * mask.size
    small = sizes <= limit
    small[0] = False
    keep = np.isin(labels, np.flatnonzero(small))
    return mask | keep


def split_sides(mask: np.ndarray, *, scan=None) -> tuple[np.ndarray, np.ndarray]:
    """Separate the two lungs into ``(left, right)`` boolean masks.

    When the source geometry is available, the component with the larger LPS X centroid
    is the patient's left lung. A mask alone uses the conventional increasing-X axis.
    """
    from scipy import ndimage

    labels, count = ndimage.label(np.asarray(mask, dtype=bool))
    if count < 2:
        return np.asarray(mask, dtype=bool), np.zeros_like(np.asarray(mask, dtype=bool))

    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    # The two biggest components are the lungs.
    biggest = np.argsort(sizes)[::-1][:2]
    centres = [np.argwhere(labels == index).mean(axis=0) for index in biggest]
    if scan is None:
        means = [centre[2] for centre in centres]
    else:
        from lungscope.io.geometry import voxel_to_world

        means = [voxel_to_world(scan, centre)[0] for centre in centres]
    order = np.argsort(means, kind="stable")
    right_index, left_index = biggest[order]
    return labels == left_index, labels == right_index


def describe_location(scan, mask: np.ndarray, xyz_mm, *, sides=None) -> str:
    """``"left upper third (approximate)"`` and friends, per `ARCHITECTURE.md` §4.

    Side comes from which lung component the point falls in, falling back to which side of the
    midline between the two lungs it is on. The third is computed in **world** millimetres, not
    slice indices: in LPS ``+z`` is superior, so a high index is the *upper* third. Deciding
    that from index order instead put every superior lesion in the lower third.
    """
    from lungscope.io.geometry import voxel_to_world, world_to_voxel

    mask = np.asarray(mask, dtype=bool)
    point = np.asarray(xyz_mm, dtype=np.float64).reshape(3)
    index = np.asarray(world_to_voxel(scan, point))
    z, y, x = (int(round(v)) for v in index)

    left, right = split_sides(mask, scan=scan) if sides is None else sides
    side = _side_of(scan, left, right, point, (z, y, x))
    third = _third_of(scan, mask, float(point[2]))
    return f"{side} {third} third (approximate)"


def _side_of(scan, left, right, point, index) -> str:
    """Which lung a world point belongs to.

    Exact voxel membership first; otherwise the side of the mid-sagittal plane that separates
    the two lung centroids. Points in the mediastinum land on one side rather than "centre",
    which is what a location sentence wants: "left upper third" beats "centre upper third" for
    a nodule beside the heart.
    """
    from lungscope.io.geometry import voxel_to_world

    shape = left.shape
    inside = all(0 <= coordinate < size for coordinate, size in zip(index, shape))
    if inside:
        if left[index] and not right[index]:
            return SIDE_LEFT
        if right[index] and not left[index]:
            return SIDE_RIGHT

    # The patient's left is the larger world x (LPS: +x points to the patient's left).
    centers = []
    for component, label in ((left, SIDE_LEFT), (right, SIDE_RIGHT)):
        rows = np.argwhere(component)
        if len(rows):
            centers.append((float(voxel_to_world(scan, rows.mean(axis=0))[0]), label))
    if len(centers) == 2:
        midline = sum(value for value, _ in centers) / 2.0
        return SIDE_LEFT if point[0] >= midline else SIDE_RIGHT
    if centers:
        # Only one lung was found; use it, so a collapsed lung still gives a side.
        return centers[0][1]
    middle = voxel_to_world(scan, (np.asarray(shape) - 1) / 2.0)
    return SIDE_LEFT if point[0] >= middle[0] else SIDE_RIGHT


def _third_of(scan, mask: np.ndarray, z_mm: float) -> str:
    """Which third of the lungs' superior-inferior extent a world z falls in."""
    from lungscope.io.geometry import voxel_to_world

    if not np.allclose(scan.direction[2, :2], 0.0):
        sites = np.argwhere(mask)
        if not len(sites):
            return THIRD_MIDDLE
        affine_z = scan.affine[2]
        z = sites @ affine_z[:3] + affine_z[3]
        return _third_from_bounds(z_mm, float(z.min()), float(z.max()))
    rows = np.flatnonzero(np.asarray(mask).any(axis=(1, 2)))
    if not len(rows):
        return THIRD_MIDDLE
    # Convert the extreme slice indices to world z instead of assuming index order: the
    # direction matrix decides whether increasing index goes superior or inferior.
    z_of = [
        float(voxel_to_world(scan, (int(row), 0, 0))[2]) for row in (rows.min(), rows.max())
    ]
    return _third_from_bounds(z_mm, min(z_of), max(z_of))


def _third_from_bounds(z_mm: float, low: float, high: float) -> str:
    if high - low <= 0:
        return THIRD_MIDDLE
    share = (z_mm - low) / (high - low)
    # LPS +z is superior, so the high end of the range is the *upper* third.
    if share > 2.0 / 3.0:
        return THIRD_UPPER
    if share > 1.0 / 3.0:
        return THIRD_MIDDLE
    return THIRD_LOWER


def coverage(mask: np.ndarray) -> float:
    """Share of the volume the mask covers. A sanity number for the gate and the logs."""
    mask = np.asarray(mask, dtype=bool)
    return float(mask.mean()) if mask.size else 0.0
