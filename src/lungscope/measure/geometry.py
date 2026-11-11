"""Measure one lesion from its mask: centroid, diameters, volume and bounding box.

`STEPS.md` step 07. Everything here is arithmetic on a mask plus the geometry that
produced it; there is no model and no tunable number.

Definitions (fixed by ``ARCHITECTURE.md`` section 4, repeated here because a wrong
choice is invisible in the output):

* **Component** -- the largest 26-connected component of the mask. 26-connectivity (the
  full ``3x3x3`` cube) is the choice because a mask resampled to 1 mm can leave a lesion
  held together only by edge- or corner-touching voxels; 6-connectivity would then report
  one nodule as two, and the smaller piece would be silently dropped.
* **``position_mm``** -- the centroid of that component in index space, converted with
  :func:`lungscope.io.geometry.voxel_to_world`. It is the mask centroid, not the centre
  of the bounding box, so it follows the lesion's mass.
* **Diameter** -- measured on the slice along the ROI's ``z`` index axis where the
  component's area is largest (at 1 mm isotropic that slice is axial). On that slice,
  ``diameter_long_mm`` is the longest in-plane extent (the in-plane Feret diameter) and
  ``diameter_short_mm`` is the extent perpendicular to it; the mean is their average.
  Distances are Euclidean millimetres, so non-isotropic spacing and an oblique
  ``direction`` are honoured. If that slice's mask has more than one piece (a 26-connected
  component can be joined only through a neighbouring slice), the diameter is measured on
  the largest piece: taking the extent across pieces would report the empty gap between
  them as lesion.
* **Volume** -- component voxel count times one voxel's volume, read from the geometry.
* **``bbox_mm``** -- ``(min_xyz, max_xyz)`` of the component's voxel centres in world
  millimetres, an axis-aligned box. A box of centres sits half a voxel inside the voxel
  extent at each face; it is a QA/display number, never a measurement.

Why the boundary is taken from :func:`skimage.measure.find_contours` rather than from
boundary *voxel centres*: centres quantise the boundary to the grid, and a Feret diameter
taken between centres loses about a voxel of length per axis. Measured on the phantom, on the
slice where the mask area is largest::

    sphere          truth   voxel-centre Feret   this module (mean)
    8 mm solid        8.0          7.83               8.29
    12 mm ground glass 12.0        11.90              12.37
    6 mm calcified     6.0          5.77               6.38

Both estimators clear the one-millimetre gate, in opposite directions and by about the same
margin. The 0.5-level contour is kept because it is the surface of the *voxel union* the mask
actually represents -- half-way between a foreground and a background voxel centre -- which is
the quantity that stays correct when a segmenter returns a ragged edge and when the crop is
resampled. A voxel-centre measure would additionally need a spacing-dependent correction, and
an uncorrected factor is exactly the silent kind of number ``ARCHITECTURE.md`` section 4
forbids.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from lungscope.io.geometry import Roi, Scan, voxel_to_world, voxel_to_world_many

#: The exact keys :func:`measure_nodule` returns. Callers and tests rely on the set.
MEASUREMENT_KEYS = (
    "position_mm",
    "diameter_long_mm",
    "diameter_short_mm",
    "diameter_mean_mm",
    "volume_mm3",
    "bbox_mm",
)

#: 26-connectivity: a voxel is joined to all 26 neighbours in the 3x3x3 cube.
STRUCTURE_26 = np.ones((3, 3, 3), dtype=bool)


def measure_nodule(mask, roi_geometry: Scan | Roi) -> dict | None:
    """Measure the largest lesion in ``mask``, in world millimetres.

    Parameters
    ----------
    mask:
        ``(Z, Y, X)`` array in the grid of ``roi_geometry``. Any dtype; non-zero is
        foreground. An all-zero mask, an empty array, or a mask with no component that
        survives 26-connectivity returns ``None``.
    roi_geometry:
        A :class:`~lungscope.io.geometry.Scan` or :class:`~lungscope.io.geometry.Roi`,
        i.e. the grid the mask lives on. Its ``spacing_xyz``, ``origin_xyz`` and
        ``direction`` are the only source of millimetres.

    Returns
    -------
    dict with exactly :data:`MEASUREMENT_KEYS`, or ``None``.

    Raises
    ------
    ValueError
        If ``mask`` is not 3-D, or its shape differs from the geometry's array shape --
        the mask would then be attached to the wrong millimetres, which is the silent
        failure ``ARCHITECTURE.md`` section 4 exists to prevent.
    """
    binary = _as_binary_mask(mask)
    if binary.size == 0:
        return None
    _check_grid_matches(binary, roi_geometry)

    component = _largest_component(binary)
    if component is None:
        return None

    indices = np.argwhere(component)  # (N, 3) in (z, y, x)
    count = int(indices.shape[0])

    # §4's centroid, mapped by the geometry module and never by local arithmetic.
    position_mm = np.asarray(
        voxel_to_world(roi_geometry, indices.mean(axis=0)), dtype=np.float64
    )

    widest = _widest_slice(component, indices)
    # The diameter is in-plane, so it needs the in-plane metric and the slice's own mask.
    in_plane = _in_plane_basis(roi_geometry)
    long_mm, short_mm = _slice_diameters(component[widest], in_plane)

    world = voxel_to_world_many(roi_geometry, indices)
    bbox_mm = (
        tuple(float(v) for v in world.min(axis=0)),
        tuple(float(v) for v in world.max(axis=0)),
    )

    return {
        "position_mm": tuple(float(v) for v in position_mm),
        "diameter_long_mm": float(long_mm),
        "diameter_short_mm": float(short_mm),
        "diameter_mean_mm": float((long_mm + short_mm) / 2.0),
        "volume_mm3": float(count * _voxel_volume_mm3(roi_geometry)),
        "bbox_mm": bbox_mm,
    }


# ------------------------------------------------------------------ the mask


def _as_binary_mask(mask) -> np.ndarray:
    array = np.asarray(mask)
    if array.ndim != 3:
        raise ValueError(f"mask must be 3-D (Z, Y, X), got shape {array.shape}")
    return array != 0


def _check_grid_matches(binary: np.ndarray, geometry: Any) -> None:
    shape = getattr(geometry, "shape_zyx", None)
    if shape is not None and tuple(int(v) for v in shape) != binary.shape:
        raise ValueError(
            f"mask shape {binary.shape} does not match the geometry's grid {tuple(shape)}; "
            "the mask would be measured against the wrong millimetres"
        )


def _largest_component(binary: np.ndarray) -> np.ndarray | None:
    """The largest 26-connected component, or ``None`` if the mask is empty."""
    from scipy import ndimage

    if not binary.any():
        return None
    labels, count = ndimage.label(binary, structure=STRUCTURE_26)
    if count == 0:  # pragma: no cover - binary.any() guarantees one component
        return None
    if count == 1:
        return binary
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0  # background
    return labels == int(np.argmax(sizes))


def _widest_slice(component: np.ndarray, indices: np.ndarray) -> int:
    """The ``z`` index where the component covers the most voxels.

    Ties go to the slice nearest the component's centroid, so a lesion that is two
    slices thick and symmetric does not depend on which tie ``argmax`` happened to see.
    """
    areas = component.sum(axis=(1, 2))
    best = np.flatnonzero(areas == areas.max())
    if best.size == 1:
        return int(best[0])
    centroid_z = float(indices[:, 0].mean())
    return int(best[int(np.argmin(np.abs(best - centroid_z)))])


# ------------------------------------------------------------------ in-plane


def _in_plane_basis(geometry: Scan | Roi) -> tuple[np.ndarray, np.ndarray]:
    """World millimetres per unit index along the ``y`` and ``x`` axes.

    Derived by differencing :func:`voxel_to_world` rather than rebuilding the affine, so this
    module never repeats index arithmetic with spacing or origin (`ARCHITECTURE.md` §4). The
    difference is exactly one voxel step of that index axis, whatever the object's geometry.
    """
    origin = np.asarray(voxel_to_world(geometry, (0, 0, 0)), dtype=np.float64)
    step_y = np.asarray(voxel_to_world(geometry, (0, 1, 0)), dtype=np.float64) - origin
    step_x = np.asarray(voxel_to_world(geometry, (0, 0, 1)), dtype=np.float64) - origin
    return step_y, step_x


def _slice_diameters(slice_mask: np.ndarray, in_plane) -> tuple[float, float]:
    """In-plane Feret diameter and the extent perpendicular to it, in millimetres.

    Only the largest 2-D piece of the slice is used. A component can be 26-connected through
    a corner in the next slice while its cross-section on this slice is two separate rings;
    measuring the extent across both would report the gap between them as tissue.
    """
    slice_mask = _largest_slice_piece(np.asarray(slice_mask, dtype=bool))
    points = _slice_contour_mm(slice_mask, in_plane)
    if points.shape[0] < 2:
        return 0.0, 0.0

    long_mm, pair = _feret(points)
    if long_mm <= 0.0:
        return 0.0, 0.0

    direction = points[pair[1]] - points[pair[0]]
    norm = float(np.linalg.norm(direction))
    if norm <= 0.0:  # pragma: no cover - long_mm > 0 guarantees this
        return long_mm, 0.0
    direction = direction / norm
    perpendicular = np.array([-direction[1], direction[0]], dtype=np.float64)
    extent = points @ perpendicular
    short_mm = float(extent.max() - extent.min())
    return float(long_mm), short_mm


def _largest_slice_piece(slice_mask: np.ndarray) -> np.ndarray:
    """The largest 8-connected piece of one slice; the slice itself if there is only one."""
    from scipy import ndimage

    if not slice_mask.any():
        return slice_mask
    labels, count = ndimage.label(slice_mask, structure=np.ones((3, 3), dtype=bool))
    if count <= 1:
        return slice_mask
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == int(np.argmax(sizes))


def _slice_contour_mm(slice_mask: np.ndarray, in_plane) -> np.ndarray:
    """Boundary of one slice as ``(N, 2)`` millimetre offsets in the slice plane.

    ``skimage.measure.find_contours`` returns ``(row, column)`` positions -- ``(y, x)``
    index order -- at the 0.5 level between foreground and background voxels. One zero
    ring is added so every contour is closed even when the lesion touches the crop edge,
    and subtracted from the coordinates afterwards. Coordinates are (y, x) fractional
    indices; ``y * step_y + x * step_x`` is their offset in millimetres, projected onto
    an orthonormal in-plane basis so that pairwise distances are Euclidean.
    """
    from skimage import measure

    padded = np.pad(np.asarray(slice_mask, dtype=np.float64), 1, mode="constant")
    contours = measure.find_contours(padded, level=0.5)
    if not contours:
        # Cannot happen when the slice holds at least one voxel: the padded array then has
        # both 0.0 and 1.0 in it, so a 0.5 level crossing exists. An empty result means an
        # empty slice, and an empty slice has no diameter.
        return np.zeros((0, 2), dtype=np.float64)

    # (y, x) index -> millimetres in the slice plane, relative to index (0, 0).
    step_y, step_x = in_plane
    basis_x = step_x / np.linalg.norm(step_x)
    orthogonal = step_y - float(step_y @ basis_x) * basis_x
    norm = float(np.linalg.norm(orthogonal))
    basis_y = orthogonal / norm if norm > 0 else np.array([0.0, -basis_x[0]])

    chunks = []
    for contour in contours:
        yx = np.asarray(contour, dtype=np.float64) - 1.0  # undo the pad
        offsets = yx[:, :1] * step_y + yx[:, 1:] * step_x
        # Coordinates in the orthonormal basis: (along step_x, along the orthogonal).
        chunks.append(
            np.column_stack((offsets @ basis_x, offsets @ basis_y))
        )
    return np.concatenate(chunks, axis=0)


def _feret(points: np.ndarray) -> tuple[float, tuple[int, int]]:
    """Longest pairwise distance between ``(N, 2)`` points, with its index pair."""
    from scipy.spatial.distance import pdist, squareform

    if points.shape[0] < 2:  # pragma: no cover - caller checks this
        return 0.0, (0, 0)
    distances = squareform(pdist(points))
    flat = int(np.argmax(distances))
    i, j = divmod(flat, distances.shape[1])
    return float(distances[i, j]), (int(i), int(j))


# ------------------------------------------------------------------ volume


def _voxel_volume_mm3(geometry: Scan | Roi) -> float:
    """One voxel's volume in mm^3, from the geometry rather than an assumed 1 mm^3."""
    value = getattr(geometry, "voxel_volume_mm3", None)
    if value is not None:
        return float(value)
    return float(np.prod(np.asarray(geometry.spacing_xyz, dtype=np.float64)))
