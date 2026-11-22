"""Geometry: the only place that converts between voxel indices and patient millimetres.

Every conversion in LungScope goes through :func:`voxel_to_world` or
:func:`world_to_voxel`. Everything else passes a :class:`Scan` or a :class:`Roi`
around, so spacing, origin and direction are applied exactly once and in one place.

Conventions:

* voxel indices are ``(z, y, x)``, in that order, matching the ``(Z, Y, X)`` arrays;
* world points are ``(x, y, z)`` millimetres in DICOM LPS;
* ``direction`` is a 3x3 matrix whose **columns** are the anatomical axis vectors of
  the index axes, i.e. ``direction[:, 0]`` is the direction of increasing ``x``.
  With ``origin``, it forms the affine ``A = direction @ diag(spacing)`` so that
  ``world = origin + A @ zyx``.

A ``Scan`` with identity direction is axis-aligned; the general case is kept because
LIDC series in particular are not always perfectly axis-aligned.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from lungscope.errors import BadGeometry

# Tolerance for "these two spacings are the same", in millimetres. A real DICOM series
# varies by rounding noise at the 1e-6 level (1.2500001 vs 1.25), never more.
SPACING_TOL_MM = 1e-3

# Permutes an index vector from (z, y, x) into (x, y, z) and back: it is its own
# inverse and an involution, so the same matrix converts either way.
FLIP_ZYX_TO_XYZ = np.array(
    [
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class Scan:
    """One volumetric CT study in its own voxel grid.

    Attributes
    ----------
    array:
        ``(Z, Y, X)`` ``int16`` HU. It is the array *after* rescale slope/intercept has
        been applied exactly once.
    spacing_xyz:
        ``(x, y, z)`` millimetre size of one voxel along each index axis.
    origin_xyz:
        ``(x, y, z)`` millimetres of the ``(0, 0, 0)`` voxel centre, LPS.
    direction:
        ``3x3`` matrix, columns are the world directions of the ``x``, ``y`` and ``z``
        index axes.
    """

    array: np.ndarray
    spacing_xyz: tuple[float, float, float]
    origin_xyz: tuple[float, float, float]
    direction: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float64))
    series_uid: str = ""
    source_format: str = ""  # "dicom" | "mhd"
    meta: dict = field(default_factory=dict)
    path: str = ""

    def __post_init__(self) -> None:
        array = np.asarray(self.array)
        if array.ndim != 3:
            raise BadGeometry(f"expected a 3-D array (Z, Y, X), got shape {array.shape}")
        direction = np.asarray(self.direction, dtype=np.float64)
        if direction.shape != (3, 3):
            raise BadGeometry(f"direction must be 3x3, got {direction.shape}")
        if not np.isfinite(direction).all():
            raise BadGeometry("direction contains a non-finite value")
        if np.isclose(np.linalg.det(direction), 0.0, atol=1e-9):
            raise BadGeometry("direction matrix is singular and cannot be inverted")
        spacing = tuple(float(v) for v in self.spacing_xyz)
        if len(spacing) != 3 or not np.isfinite(spacing).all():
            raise BadGeometry(f"spacing must be three finite numbers, got {self.spacing_xyz}")
        if any(v <= 0 for v in spacing):
            raise BadGeometry(f"spacing must be positive, got {spacing}")
        origin = tuple(float(v) for v in self.origin_xyz)
        if len(origin) != 3 or not np.isfinite(origin).all():
            raise BadGeometry(f"origin must be three finite numbers, got {self.origin_xyz}")
        # Frozen dataclass: write normalised values through object.__setattr__.
        object.__setattr__(self, "array", array)
        object.__setattr__(self, "direction", direction)
        object.__setattr__(self, "spacing_xyz", spacing)
        object.__setattr__(self, "origin_xyz", origin)

    # -- shapes ---------------------------------------------------------------
    @property
    def shape_zyx(self) -> tuple[int, int, int]:
        return tuple(int(v) for v in self.array.shape)  # type: ignore[return-value]

    @property
    def shape_xyz(self) -> tuple[int, int, int]:
        z, y, x = self.shape_zyx
        return (x, y, z)

    @property
    def voxel_volume_mm3(self) -> float:
        sx, sy, sz = self.spacing_xyz
        return sx * sy * sz

    # -- the affine -----------------------------------------------------------
    @property
    def affine(self) -> np.ndarray:
        """``4x4`` mapping homogeneous ``(z, y, x, 1)`` to ``(x, y, z, 1)`` mm.

        The index vector is ``(z, y, x)`` while ``direction`` and ``spacing_xyz`` are
        expressed in ``(x, y, z)`` order, so the axis order is flipped between them::

            world = direction @ diag(spacing_xyz) @ FLIP @ index_zyx + origin

        ``FLIP`` permutes ``(z, y, x)`` into ``(x, y, z)``. Getting this wrong swaps
        the slice axis with an in-plane axis, which is the exact silent geometry bug
        ``ARCHITECTURE.md`` section 4 exists to prevent: the volume still looks
        plausible, but every millimetre is attached to the wrong index.
        """
        matrix = np.eye(4, dtype=np.float64)
        matrix[:3, :3] = (
            self.direction
            @ np.diag(np.asarray(self.spacing_xyz, dtype=np.float64))
            @ FLIP_ZYX_TO_XYZ
        )
        matrix[:3, 3] = np.asarray(self.origin_xyz)
        return matrix

    def with_array(self, array: np.ndarray, **changes) -> "Scan":
        """A copy with a new array (and optionally new geometry)."""
        return replace(self, array=array, **changes)


@dataclass(frozen=True)
class Roi:
    """A resampled, padded crop that remembers its own geometry.

    ``origin_xyz`` is the world position of the ROI's ``(0, 0, 0)`` voxel, so ROI
    indices convert back to the source scan's world coordinates with the normal
    :func:`voxel_to_world`; there is no separate ROI arithmetic.
    """

    array: np.ndarray
    spacing_xyz: tuple[float, float, float]
    origin_xyz: tuple[float, float, float]
    direction: np.ndarray
    center_zyx: tuple[float, float, float]

    @property
    def shape_zyx(self) -> tuple[int, int, int]:
        return tuple(int(v) for v in self.array.shape)  # type: ignore[return-value]

    @property
    def center_xyz_mm(self) -> tuple[float, float, float]:
        return voxel_to_world(self, self.center_zyx)  # type: ignore[arg-type]

    def as_scan(self) -> Scan:
        """The ROI as a :class:`Scan`, so the same converters apply to it."""
        return Scan(
            array=self.array,
            spacing_xyz=self.spacing_xyz,
            origin_xyz=self.origin_xyz,
            direction=self.direction,
            source_format="roi",
        )


# --------------------------------------------------------------------------- core


def _as_point_zyx(point) -> np.ndarray:
    arr = np.asarray(point, dtype=np.float64).reshape(-1)
    if arr.size != 3:
        raise ValueError(f"expected three coordinates, got {arr.size}")
    return arr


def voxel_to_world(scan: Scan | Roi, zyx) -> np.ndarray:
    """Convert one ``(z, y, x)`` voxel index to ``(x, y, z)`` millimetres, LPS.

    Fractional indices are allowed and are what makes trilinear sampling possible.
    """
    affine = scan.affine if isinstance(scan, Scan) else _affine_of(scan)
    index = _as_point_zyx(zyx)
    world = affine[:3, :3] @ index + affine[:3, 3]
    return world


def world_to_voxel(scan: Scan | Roi, xyz_mm) -> np.ndarray:
    """Convert one ``(x, y, z)`` millimetre point to fractional ``(z, y, x)``.

    The inverse is computed from the affine, so direction is honoured.
    """
    affine = scan.affine if isinstance(scan, Scan) else _affine_of(scan)
    point = _as_point_zyx(xyz_mm)
    try:
        inverse = np.linalg.inv(affine[:3, :3])
    except np.linalg.LinAlgError as exc:  # pragma: no cover - guarded by Scan.__post_init__
        raise BadGeometry("affine is singular; cannot map world back to voxels") from exc
    return inverse @ (point - affine[:3, 3])


def voxel_to_world_many(scan: Scan | Roi, zyx: np.ndarray) -> np.ndarray:
    """Vectorised form of :func:`voxel_to_world` for an ``(N, 3)`` array."""
    affine = scan.affine if isinstance(scan, Scan) else _affine_of(scan)
    points = np.asarray(zyx, dtype=np.float64).reshape(-1, 3)
    return points @ affine[:3, :3].T + affine[:3, 3]


def world_to_voxel_many(scan: Scan | Roi, xyz_mm: np.ndarray) -> np.ndarray:
    """Vectorised form of :func:`world_to_voxel` for an ``(N, 3)`` array."""
    affine = scan.affine if isinstance(scan, Scan) else _affine_of(scan)
    points = np.asarray(xyz_mm, dtype=np.float64).reshape(-1, 3)
    inverse = np.linalg.inv(affine[:3, :3])
    return (points - affine[:3, 3]) @ inverse.T


def _affine_of(roi: Roi) -> np.ndarray:
    """``4x4`` for a ROI: ``(z, y, x, 1)`` -> ``(x, y, z, 1)`` millimetres.

    Same convention as :attr:`Scan.affine`. The index vector is ``(z, y, x)`` while
    ``direction`` and ``spacing_xyz`` are in ``(x, y, z)`` order, so the axes must be
    *flipped*, not reversed. Reversing the spacing alone maps an index step onto the
    wrong world axis (z index moves along world x) with anisotropic voxels.
    """
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = (
        np.asarray(roi.direction, dtype=np.float64)
        @ np.diag(np.asarray(roi.spacing_xyz, dtype=np.float64))
        @ FLIP_ZYX_TO_XYZ
    )
    matrix[:3, 3] = np.asarray(roi.origin_xyz, dtype=np.float64)
    return matrix


# ------------------------------------------------------------------ orientation


def slice_positions_along_normal(
    positions_xyz: np.ndarray, normal_xyz
) -> np.ndarray:
    """Project slice origins onto the slice normal, giving one scalar per slice.

    Sorting by this value orders the slices anatomically regardless of the order the
    files happen to be listed in.
    """
    positions = np.asarray(positions_xyz, dtype=np.float64).reshape(-1, 3)
    normal = np.asarray(normal_xyz, dtype=np.float64).reshape(3)
    norm = np.linalg.norm(normal)
    if norm == 0:
        raise BadGeometry("slice normal is the zero vector")
    return positions @ (normal / norm)


def check_regular_spacing(positions_xyz: np.ndarray, normal_xyz, tol: float = SPACING_TOL_MM):
    """Return ``(sorted_positions, spacing)`` or raise :class:`BadGeometry`.

    Detects the two failures that silently corrupt a volume: irregular gaps between
    slices, and a duplicated slice position. A single missing slice in the middle
    shows up as an irregular gap and is caught by the same test.
    """
    projected = slice_positions_along_normal(positions_xyz, normal_xyz)
    order = np.argsort(projected)
    ordered = projected[order]
    if ordered.size < 2:
        raise BadGeometry("a volume needs at least two slices")
    steps = np.diff(ordered)
    if np.any(steps <= tol):
        raise BadGeometry(
            "duplicate or out-of-order slice positions: "
            f"minimum step {float(steps.min()):.6f} mm"
        )
    spacing = float(np.median(steps))
    deviation = np.abs(steps - spacing)
    if float(deviation.max()) > tol:
        raise BadGeometry(
            "irregular slice spacing: "
            f"median {spacing:.6f} mm, worst step {float(steps[deviation.argmax()]):.6f} mm, "
            f"tolerance {tol} mm"
        )
    return order, spacing


# --------------------------------------------------------------------- resample


def resample(
    scan: Scan,
    new_spacing_xyz,
    is_mask: bool = False,
) -> Scan:
    """Resample to a new spacing. Linear for images, nearest for masks.

    The new grid keeps the original origin for voxel ``(0, 0, 0)`` and the original
    direction; only the spacing (and therefore the extent) changes. The output is
    centred on the input's centre so that anatomy does not drift at the edges.
    """
    from scipy import ndimage

    target = tuple(float(v) for v in new_spacing_xyz)
    if len(target) != 3 or any(v <= 0 for v in target):
        raise BadGeometry(f"new spacing must be three positive numbers, got {new_spacing_xyz}")

    source_spacing = np.asarray(scan.spacing_xyz, dtype=np.float64)
    target_spacing = np.asarray(target, dtype=np.float64)
    if np.allclose(source_spacing, target_spacing, atol=1e-9):
        return scan

    source_shape = np.asarray(scan.shape_zyx, dtype=np.float64)
    zoom = source_spacing[::-1] / target_spacing[::-1]  # (Z, Y, X) order
    new_shape = np.maximum(np.round(source_shape * zoom).astype(int), 1)

    order = 0 if is_mask else 1
    dtype = scan.array.dtype if is_mask else np.float32
    resampled = ndimage.zoom(scan.array.astype(np.float32 if order else scan.array.dtype), zoom, order=order)
    # ndimage.zoom rounds the output size; crop or pad to the exact shape so the
    # affine below stays consistent with the array.
    resampled = _fit_shape(resampled, tuple(int(v) for v in new_shape), is_mask)

    # Keep the volume centred: shift the origin by half the extent difference.
    old_extent = (source_shape - 1) * source_spacing[::-1]
    new_extent = (np.asarray(new_shape) - 1) * target_spacing[::-1]
    shift_zyx = (old_extent - new_extent) / 2.0
    shift_xyz = shift_zyx[::-1]
    new_origin = np.asarray(scan.origin_xyz) + scan.direction @ shift_xyz

    output = resampled.astype(dtype, copy=False)
    if not is_mask:
        output = np.rint(output).astype(np.int16)
    return scan.with_array(output, spacing_xyz=target, origin_xyz=tuple(float(v) for v in new_origin))


def _fit_shape(array: np.ndarray, shape_zyx: tuple[int, int, int], is_mask: bool) -> np.ndarray:
    """Crop or pad an array to ``shape_zyx``, padding at the high end."""
    if array.shape == shape_zyx:
        return array
    slices = tuple(slice(0, min(have, want)) for have, want in zip(array.shape, shape_zyx))
    trimmed = array[slices]
    if trimmed.shape == shape_zyx:
        return trimmed
    pad = [(0, want - have) for have, want in zip(trimmed.shape, shape_zyx)]
    if is_mask:
        return np.pad(trimmed, pad, mode="constant", constant_values=0)
    # Pad with the edge value: -1000 HU (air) is the documented ROI pad.
    return np.pad(trimmed, pad, mode="edge")


# ----------------------------------------------------------------------- crop


def crop_roi(
    scan: Scan,
    center_xyz_mm,
    size_vox,
    spacing_xyz,
    pad_hu: int = -1000,
    is_mask: bool = False,
) -> Roi:
    """Resampled, padded, cube crop centred on a world point.

    The ROI is resampled to ``spacing_xyz`` and its own origin is recorded, so ROI
    voxels map back to world millimetres with :func:`voxel_to_world` and no extra
    arithmetic. ``size_vox`` is the output cube edge in voxels; parts that fall
    outside the scan are filled with ``pad_hu``.

    ``is_mask`` selects nearest-neighbour instead of linear interpolation. That is a fixed rule
    in `ARCHITECTURE.md` section 4 ("images with linear, masks with nearest-neighbour"), and it
    is not cosmetic: a consensus mask can be a single slice thick on a 0.6 mm grid, and linear
    interpolation then averages it toward zero everywhere and the cube comes back empty. Nearest
    keeps every surviving source voxel, and cannot invent half-voxels on the boundary either.
    """
    from scipy import ndimage

    spacing = tuple(float(v) for v in spacing_xyz)
    if isinstance(size_vox, int):
        size = (size_vox, size_vox, size_vox)
    else:
        size = tuple(int(v) for v in size_vox)
    if len(size) != 3 or any(v <= 0 for v in size):
        raise BadGeometry(f"size_vox must be three positive integers, got {size_vox}")

    center = np.asarray(center_xyz_mm, dtype=np.float64).reshape(3)
    # ROI origin = centre minus half a cube, in world millimetres along the scan axes.
    half_extent_xyz = np.asarray(spacing, dtype=np.float64) * (np.asarray(size[::-1]) - 1) / 2.0
    origin_xyz = center - scan.direction @ half_extent_xyz

    # Build the ROI grid's samples by mapping each output voxel back into the source.
    roi_axes = [np.arange(n, dtype=np.float64) for n in size[::-1]]  # x, y, z
    gx, gy, gz = np.meshgrid(*roi_axes, indexing="ij")
    # (x, y, z) for every output voxel, then to source (z, y, x).
    xyz = (
        np.asarray(origin_xyz)[None, None, None, :]
        + gx[..., None] * spacing[0] * scan.direction[:, 0]
        + gy[..., None] * spacing[1] * scan.direction[:, 1]
        + gz[..., None] * spacing[2] * scan.direction[:, 2]
    )
    source_inverse = np.linalg.inv(scan.direction @ np.diag(np.asarray(scan.spacing_xyz)))
    source_zyx = (xyz - np.asarray(scan.origin_xyz)) @ source_inverse.T

    # ndimage takes one coordinate array per axis of the source array, in (Z, Y, X).
    coordinates = [source_zyx[..., 2], source_zyx[..., 1], source_zyx[..., 0]]
    # Masks are nearest-neighbour, images are linear (`ARCHITECTURE.md` section 4). Linear on a
    # mask averages a thin lesion toward zero: a mask one slice thick on a 0.6 mm grid vanishes
    # entirely, which is how 2 of 2,389 cubes came back empty even with the right mask.
    order = 0 if is_mask else 1
    values = ndimage.map_coordinates(
        scan.array,
        coordinates,
        output=np.float32,
        order=order,
        mode="constant",
        cval=0.0 if is_mask else float(pad_hu),
        prefilter=False,
    )
    # `values` is indexed (x, y, z) because the meshgrid was built that way; the
    # project convention is (Z, Y, X), so transpose.
    output = np.rint(values).astype(np.int16).transpose(2, 1, 0)

    return Roi(
        array=output,
        spacing_xyz=spacing,
        origin_xyz=tuple(float(v) for v in origin_xyz),
        direction=scan.direction.copy(),
        center_zyx=tuple(float(v) for v in (np.asarray(size[::-1]) - 1) / 2.0),
    )
