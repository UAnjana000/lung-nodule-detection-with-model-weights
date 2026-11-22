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


def lung_mask(scan, *, config=None) -> np.ndarray:
    """A boolean ``(Z, Y, X)`` mask of both lungs.

    Steps, each of which exists because skipping it fails on real data:

    1. threshold at the configured HU (lungs are air, well below soft tissue);
    2. keep the connected components that together carry most of the supra-threshold volume,
       which discards trachea, bowel gas and the scanner's air outside the body;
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

    labels, count = ndimage.label(air)
    if count > 1:
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0  # background
        # Air outside the body is the largest supra-threshold component in most scans, and it
        # touches the volume's edge. Dropping border-touching components is what separates the
        # lungs from the air the patient is lying in; taking "the biggest components" instead
        # produced a mask covering 72% of the phantom.
        touching = np.unique(
            np.concatenate(
                [
                    labels[0, :, :].ravel(),
                    labels[-1, :, :].ravel(),
                    labels[:, 0, :].ravel(),
                    labels[:, -1, :].ravel(),
                    labels[:, :, 0].ravel(),
                    labels[:, :, -1].ravel(),
                ]
            )
        )
        keep = np.zeros_like(sizes, dtype=bool)
        keep[1:] = sizes[1:] > 0
        keep[touching] = False
        if keep.any():
            # ...and never keep a sliver: below `min_component_share` of the largest real
            # component it is trachea or bowel gas, not a lung.
            smallest = config.min_component_share * float(sizes[keep].max())
            keep &= sizes >= smallest
        lungs = np.isin(labels, np.flatnonzero(keep))
    else:
        lungs = air.copy()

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


def split_sides(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Separate the two lungs into ``(left, right)`` boolean masks.

    The patient's left is the image's right: after `load_scan` orders slices into LPS, the
    ``x`` index grows towards the patient's left, so the component with the larger mean ``x``
    is the patient's left lung.
    """
    from scipy import ndimage

    labels, count = ndimage.label(np.asarray(mask, dtype=bool))
    if count < 2:
        return np.asarray(mask, dtype=bool), np.zeros_like(np.asarray(mask, dtype=bool))

    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    # The two biggest components are the lungs.
    biggest = np.argsort(sizes)[::-1][:2]
    means = [float(np.argwhere(labels == index)[:, 2].mean()) for index in biggest]
    left_index = biggest[int(np.argmax(means))]
    right_index = biggest[int(np.argmin(means))]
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

    left, right = split_sides(mask) if sides is None else sides
    side = _side_of(mask, left, right, point, (z, y, x))
    third = _third_of(scan, mask, float(point[2]))
    return f"{side} {third} third (approximate)"


def _side_of(mask, left, right, point, index) -> str:
    """Which lung a world point belongs to.

    Exact voxel membership first; otherwise the side of the mid-sagittal plane that separates
    the two lung centroids. Points in the mediastinum land on one side rather than "centre",
    which is what a location sentence wants: "left upper third" beats "centre upper third" for
    a nodule beside the heart.
    """
    z, y, x = index
    inside = (
        0 <= z < mask.shape[0] and 0 <= y < mask.shape[1] and 0 <= x < mask.shape[2]
    )
    if inside:
        if left[z, y, x] and not right[z, y, x]:
            return SIDE_LEFT
        if right[z, y, x] and not left[z, y, x]:
            return SIDE_RIGHT

    # The patient's left is the larger world x (LPS: +x points to the patient's left).
    centers = []
    for component, label in ((left, SIDE_LEFT), (right, SIDE_RIGHT)):
        rows = np.argwhere(component)
        if len(rows):
            centers.append((float(rows[:, 2].mean()), label))
    if len(centers) == 2:
        midline = sum(value for value, _ in centers) / 2.0
        return SIDE_LEFT if x >= midline else SIDE_RIGHT
    if centers:
        # Only one lung was found; use it, so a collapsed lung still gives a side.
        return centers[0][1]
    return SIDE_LEFT if x >= mask.shape[2] / 2.0 else SIDE_RIGHT


def _third_of(scan, mask: np.ndarray, z_mm: float) -> str:
    """Which third of the lungs' superior-inferior extent a world z falls in."""
    from lungscope.io.geometry import voxel_to_world

    rows = np.flatnonzero(np.asarray(mask).any(axis=(1, 2)))
    if not len(rows):
        return THIRD_MIDDLE
    # Convert the extreme slice indices to world z instead of assuming index order: the
    # direction matrix decides whether increasing index goes superior or inferior.
    z_of = [
        float(voxel_to_world(scan, (int(row), 0, 0))[2]) for row in (rows.min(), rows.max())
    ]
    low, high = min(z_of), max(z_of)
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
