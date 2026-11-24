"""LIDC-IDRI annotations: clustering readers' marks into nodules, masks, and labels.

Why this does not call ``pylidc``'s mask helpers
----------------------------------------------
``pylidc`` is installed and its **data** is exactly what is needed -- ``pylidc.sqlite`` ships
every annotation, contour polygon and rating for all 1,018 scans. But its mask code cannot run
on the numpy this project uses: eight lines in the package use aliases numpy 2 removed
(``np.float`` four times, ``np.int`` three, ``np.bool`` once), so ``bbox()``,
``boolean_mask()`` and ``contours_matrix()`` all raise ``AttributeError``. Measured, not
assumed: ``scripts/probe_pylidc_masks.py`` lists the eight lines.

Rather than patching pylidc's source, the tables are read directly and the contours are
rasterised here with ``skimage.draw.polygon``. The data is identical; only the code path is ours.
``scripts/probe_pylidc_masks.py`` records which eight lines of pylidc are broken and why.

The step-04 probes settled three things, and each changed the design:

1. ``annotations._nodule_id`` is **not** a cross-reader cluster id: across all 883 annotated
   scans it is unique per row (0 scans repeat one). Clustering is therefore computed here, from
   spatial overlap, in :func:`cluster_nodules`.
2. The ``contours`` table has **no** slice-index column -- only ``image_z_position`` (mm) and
   ``dicom_file_name``. A slice index therefore has to be derived from the z position through
   the loaded volume's own geometry (:class:`SliceGrid`). Deriving it from the file name would be
   wrong here: this project's reader reorders slices and drops exact duplicates, so a position in
   the annotations' file list is not the same as a z index in the loaded volume.
3. ``contours.coords`` stores pairs in **``(x, y)`` order, i.e. ``(col, row)``**, matching LIDC's
   ``xCoord``/``yCoord``. Measured, not assumed: ``scripts/probe_coord_order.py`` converts each
   contour's centroid under both readings and compares with LUNA16's centre for the same series,
   giving a median 5.2 mm against 63.8 mm for the swapped reading. Reading them as ``(row, col)``
   mirrors every mask across the diagonal while still looking plausible, which is why
   :func:`parse_coords` does the swap in exactly one place.

Every contour row has ``inclusion = 1`` in this database, so nothing is skipped today; the flag is
still honoured because an augmented sample may set it.

Conventions
-----------
* masks are ``uint8`` ``(Z, Y, X)``, ``1`` inside the lesion, on the scan's own voxel grid;
* a *cluster* is one lesion and groups one annotation per reader who marked it;
* a reader's mask is the union of that reader's polygons; the consensus mask needs
  ``level`` of the readers to agree;
* a missing label is ``None`` and never a negative (``ARCHITECTURE.md`` section 5.3).
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from lungscope.io.geometry import Scan, world_to_voxel_many

#: Solidity thresholds, ``ARCHITECTURE.md`` section 5.3 (median texture rating).
GGO_MAX = 1.5
PART_SOLID_MIN, PART_SOLID_MAX = 2.5, 3.5
SOLID_MIN = 4.5

#: Calcification: rating 6 means absent, 1-5 mean a pattern is present.
CALCIFICATION_ABSENT = 6

#: LIDC contours belong to lesions >= 3 mm; smaller marks have no contour and no rating.
MIN_NODULE_MM = 3.0


# ============================================================== the annotation data


@dataclass(frozen=True)
class Contour:
    """One reader's outline on one slice.

    ``z_mm`` is the authoritative position: it is what the annotation file stored, and it is
    what this project converts to a slice index once the scan is open. A slice index cannot be
    stored here, because the database's own index counts *files* in its own order while this
    project's reader reorders slices and drops exact duplicates -- the two indices are not
    interchangeable, and conflating them shifts a mask by a slice.
    """

    z_mm: float
    points_rc: np.ndarray  # (N, 2) float, raw DICOM (row, col)
    inclusion: bool = True
    #: Set only by tests and by callers that already know the index; production code resolves
    #: it from ``z_mm`` through :class:`SliceGrid`.
    slice_index: int | None = None


@dataclass(frozen=True)
class SliceGrid:
    """Maps a millimetre z position onto an index in a particular volume.

    Built from the :class:`~lungscope.io.geometry.Scan` that was actually loaded, so the index
    reflects that volume's ordering (which may differ from the annotation file's file order).
    """

    origin_z: float
    spacing_z: float
    n_slices: int

    @classmethod
    def from_scan(cls, scan) -> "SliceGrid":
        return cls(
            origin_z=float(scan.origin_xyz[2]),
            spacing_z=float(scan.spacing_xyz[2]),
            n_slices=int(scan.shape_zyx[0]),
        )

    def index_of(self, z_mm: float) -> int:
        """Nearest slice index for a position in millimetres."""
        return int(round((float(z_mm) - self.origin_z) / self.spacing_z))

    def distance_mm(self, z_mm: float) -> float:
        """How far ``z_mm`` is from the nearest slice plane."""
        index = self.index_of(z_mm)
        return abs((self.origin_z + index * self.spacing_z) - float(z_mm))

    def check_positions(self, z_values, tolerance_mm: float = 0.05) -> None:
        """Raise if the annotation's slice positions do not sit on this volume's planes.

        This is the check that catches a geometry mismatch *before* it becomes a shifted mask,
        and it is done per scan rather than per contour because that is where the evidence is:
        nearest-plane snapping is by construction within half a spacing, so asking one contour
        "are you close to a plane?" can never fail. Asking whether the *whole set* of positions
        lands on planes within ``tolerance_mm`` can, and does -- measured on real data, 1,021
        contours over 40 scans were all within 0.000 mm, so 0.05 mm is a generous limit that a
        wrong spacing or origin still breaks.
        """
        values = [float(v) for v in z_values]
        if not values:
            return
        worst = max(self.distance_mm(v) for v in values)
        if worst > tolerance_mm:
            offending = max(values, key=self.distance_mm)
            raise ValueError(
                f"{len(values)} contour position(s) do not lie on this volume's slice planes: "
                f"worst is z={offending:.3f} mm, {self.distance_mm(offending):.3f} mm off a "
                f"plane (origin_z={self.origin_z:.3f}, spacing_z={self.spacing_z:.4f}, "
                f"tolerance {tolerance_mm} mm). The annotation and the volume disagree."
            )


@dataclass(frozen=True)
class Annotation:
    """One reader's verdict on one lesion in one scan."""

    annotation_id: int
    scan_id: int
    contours: tuple[Contour, ...] = ()
    texture: int | None = None
    calcification: int | None = None
    subtlety: int | None = None
    internal_structure: int | None = None
    sphericity: int | None = None
    margin: int | None = None
    lobulation: int | None = None
    spiculation: int | None = None
    malignancy: int | None = None
    diameter_mm: float = float("nan")


@dataclass
class NoduleCluster:
    """The readers' annotations that refer to one lesion."""

    scan_id: int
    patient_id: str
    series_uid: str
    annotations: list[Annotation] = field(default_factory=list)
    voxel_mask: np.ndarray | None = None  # consensus mask, set by consensus_mask()
    bbox_zyx: tuple[slice, slice, slice] | None = None
    #: How a contour's millimetre position maps onto this volume's slices.
    grid: SliceGrid | None = None

    @property
    def n_readers(self) -> int:
        return len(self.annotations)

    @property
    def nodule_uid(self) -> str:
        """Stable id: the earliest annotation in the cluster.

        Not a hash of the geometry, because that would change if a contour were re-read
        slightly differently; the smallest annotation id is stable across runs and unique
        within a scan.
        """
        return f"{self.series_uid}_{min(a.annotation_id for a in self.annotations)}"


# ------------------------------------------------------------------- reading tables


def default_database() -> Path:
    """`pylidc.sqlite` from the installed package.

    The annotations are shipped inside pylidc rather than in a separate download, and
    ``JARVIS.md`` records that. Reading it needs no network and no DICOM.
    """
    import pylidc  # noqa: PLC0415

    return Path(pylidc.__file__).parent / "pylidc.sqlite"


def load_annotations(
    database: Path | None = None, *, scan_ids: tuple[int, ...] | None = None,
) -> tuple[dict, dict]:
    """Read annotation tables, optionally restricted to the requested scan IDs.

    Returns ``(scans, annotations)`` where ``scans`` maps ``scan_id -> row`` and
    ``annotations`` maps ``scan_id -> [Annotation, ...]``. Grouping here rather than per scan
    keeps the whole build to one pass over a 25 MB file.

    Read-only (``mode=ro``) so a bug cannot damage the package's database, and so two
    processes can read it at once.
    """
    database = Path(database) if database else default_database()
    if not database.is_file():
        raise FileNotFoundError(f"no pylidc database at {database}; is pylidc installed?")

    parameters = () if scan_ids is None else tuple(dict.fromkeys(scan_ids))
    if scan_ids is not None and not parameters:
        return {}, {}
    placeholders = ",".join("?" for _ in parameters)
    scan_filter = f" where id in ({placeholders})" if parameters else ""
    annotation_filter = f" where scan_id in ({placeholders})" if parameters else ""
    contour_filter = (
        f" where annotation_id in (select id from annotations{annotation_filter})" if parameters else ""
    )
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    try:
        scan_rows = connection.execute(
            "select id, patient_id, series_instance_uid, slice_thickness, pixel_spacing "
            "from scans" + scan_filter, parameters,
        ).fetchall()
        annotation_rows = connection.execute(
            "select id, scan_id, texture, calcification, subtlety, internalStructure, "
            "sphericity, margin, lobulation, spiculation, malignancy from annotations" + annotation_filter,
            parameters,
        ).fetchall()
        contour_rows = connection.execute(
            "select annotation_id, inclusion, image_z_position, dicom_file_name, coords "
            "from contours" + contour_filter, parameters,
        ).fetchall()
    finally:
        connection.close()

    scans = {
        int(row[0]): {
            "patient_id": str(row[1] or ""),
            "series_uid": str(row[2] or ""),
            "slice_thickness": _float_or_none(row[3]),
            "pixel_spacing": _float_or_none(row[4]),
        }
        for row in scan_rows
    }

    contours_by_annotation: dict[int, list[Contour]] = {}
    for annotation_id, inclusion, z_mm, _dicom_name, coords in contour_rows:
        points = parse_coords(coords)
        if not len(points):
            continue
        contours_by_annotation.setdefault(int(annotation_id), []).append(
            Contour(
                z_mm=float(z_mm),
                points_rc=points,
                inclusion=bool(inclusion),
            )
        )

    annotations_by_scan: dict[int, list[Annotation]] = {}
    for row in annotation_rows:
        annotation_id, scan_id = int(row[0]), int(row[1])
        annotation = Annotation(
            annotation_id=annotation_id,
            scan_id=scan_id,
            contours=tuple(contours_by_annotation.get(annotation_id, ())),
            texture=_int_or_none(row[2]),
            calcification=_int_or_none(row[3]),
            subtlety=_int_or_none(row[4]),
            internal_structure=_int_or_none(row[5]),
            sphericity=_int_or_none(row[6]),
            margin=_int_or_none(row[7]),
            lobulation=_int_or_none(row[8]),
            spiculation=_int_or_none(row[9]),
            malignancy=_int_or_none(row[10]),
        )
        annotations_by_scan.setdefault(scan_id, []).append(annotation)

    for values in annotations_by_scan.values():
        values.sort(key=lambda a: a.annotation_id)
    return scans, annotations_by_scan


def parse_coords(text: str) -> np.ndarray:
    """``"364,172\\n364,171"`` -> ``(N, 2)`` float array of ``(row, col)`` indices.

    The database stores pairs in **``(x, y)`` order**, which is ``(col, row)``: LIDC's XML calls
    them ``xCoord``/``yCoord`` and stores them that way. This was measured rather than assumed --
    ``scripts/probe_coord_order.py`` converts each contour's centroid under both readings and
    compares with LUNA16's centre for the same series, and the x-first reading lands a median
    5.2 mm away against 63.8 mm for the other. Reading them as ``(row, col)`` mirrors every mask
    across the diagonal, which is what the first version of this module did before the check.

    The swap happens here, once, so every caller sees array order and no other module has to
    remember the convention.
    """
    if not text:
        return np.zeros((0, 2), dtype=np.float64)
    rows = []
    for line in text.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(",")
        if len(parts) != 2:
            continue
        x_coord, y_coord = float(parts[0]), float(parts[1])
        rows.append((y_coord, x_coord))
    return np.asarray(rows, dtype=np.float64).reshape(-1, 2)


def _int_or_none(value) -> int | None:
    return None if value is None else int(value)


def _float_or_none(value) -> float | None:
    return None if value is None else float(value)


# ------------------------------------------------------------------------ clustering


def reader_mask(
    annotation: Annotation,
    shape_zyx: tuple[int, int, int],
    grid: SliceGrid | None = None,
) -> np.ndarray:
    """One reader's nodule as a ``uint8`` mask: the union of that reader's polygons.

    Polygons are filled with ``skimage.draw.polygon``. The slice comes from the annotation's
    stored ``z_mm`` resolved through ``grid`` -- the volume's own geometry -- rather than from
    any index stored with the annotation, because the two orderings differ (see
    :class:`Contour`). A contour whose ``z_mm`` does not land on a slice plane within half a
    slice is an error: it means the annotation and the volume disagree about geometry, and a
    silently snapped or clipped mask would look plausible while being wrong.
    """
    from skimage.draw import polygon  # noqa: PLC0415

    mask = np.zeros(shape_zyx, dtype=np.uint8)
    n_z, n_y, n_x = shape_zyx
    for contour in annotation.contours:
        if not contour.inclusion:
            continue
        z = _resolve_slice(contour, grid, n_z, annotation.annotation_id)
        rr, cc = polygon(contour.points_rc[:, 0], contour.points_rc[:, 1], shape=(n_y, n_x))
        mask[z, rr, cc] = 1
    return mask


def _resolve_slice(
    contour: Contour, grid: SliceGrid | None, n_z: int, annotation_id: int
) -> int:
    """The volume slice index for a contour, refusing anything that does not fit."""
    if contour.slice_index is not None:
        z = int(contour.slice_index)
        if not 0 <= z < n_z:
            raise ValueError(
                f"annotation {annotation_id} has a contour on slice {z}, "
                f"outside the volume's {n_z} slices"
            )
        return z
    if grid is None:
        raise ValueError(
            f"annotation {annotation_id} stores a position in mm but no SliceGrid was given; "
            "pass grid=SliceGrid.from_scan(scan) so the slice can be resolved"
        )
    z = grid.index_of(contour.z_mm)
    if not 0 <= z < n_z:
        raise ValueError(
            f"annotation {annotation_id} has a contour at z={contour.z_mm:.2f} mm, "
            f"outside the volume's {n_z} slices"
        )
    return z


def _overlaps(a: Annotation, b: Annotation, shape_zyx) -> bool:
    """Whether two readers' masks share a voxel."""
    if not a.contours or not b.contours:
        return False
    a_slices = {c.slice_index for c in a.contours if c.inclusion}
    b_slices = {c.slice_index for c in b.contours if c.inclusion}
    if not a_slices & b_slices:
        # Cheap rejection before rasterizing: polygons on disjoint planes cannot intersect.
        return False
    return bool(np.any(reader_mask(a, shape_zyx) & reader_mask(b, shape_zyx)))


def cluster_nodules(
    scan_row,
    annotations: list[Annotation] | None = None,
    *,
    scan: Scan | None = None,
    shape_zyx: tuple[int, int, int] | None = None,
    grid: SliceGrid | None = None,
    min_overlap: int = 1,
) -> list[NoduleCluster]:
    """Group annotations of the same lesion.

    Two annotations join a cluster when their masks overlap by at least ``min_overlap``
    voxels. That is the rule LIDC itself implies -- readers outlining the same nodule land on
    the same voxels -- and it needs no threshold on centroid distance, which would depend on
    lesion size.

    ``scan_row`` may be a mapping with ``scan_id``/``patient_id``/``series_uid`` (as read from
    the database) or a manifest row. ``grid`` defaults to one built from ``scan``; supplying
    neither makes contour positions unresolvable, which is refused rather than guessed.

    Transitive grouping is deliberate: with three readers, A can overlap B and B overlap C
    while A misses C, and those are one lesion.
    """
    info = _cluster_context(scan_row, scan)
    if annotations is None:
        _, by_scan = load_annotations()
        annotations = by_scan.get(info["scan_id"], [])
    annotations = [a for a in annotations if a.contours]
    if not annotations:
        return []

    if shape_zyx is None:
        shape_zyx = _shape_of(info, scan)
    if grid is None:
        grid = SliceGrid.from_scan(scan) if scan is not None else None
    if grid is not None:
        # One check for the whole scan: every contour's position must sit on a slice plane.
        # Snapping is within half a spacing by definition, so a per-contour proximity test could
        # never fail; comparing the whole set against the grid's planes can, and it is done here
        # so a geometry mismatch is caught before any mask is written.
        grid.check_positions(
            [c.z_mm for a in annotations for c in a.contours if c.inclusion]
        )

    masks = {a.annotation_id: reader_mask(a, shape_zyx, grid) for a in annotations}
    parent = {a.annotation_id: a.annotation_id for a in annotations}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        root_x, root_y = find(x), find(y)
        if root_x != root_y:
            parent[max(root_x, root_y)] = min(root_x, root_y)

    for i, first in enumerate(annotations):
        for second in annotations[i + 1 :]:
            overlap = int(np.count_nonzero(masks[first.annotation_id] & masks[second.annotation_id]))
            if overlap >= min_overlap:
                union(first.annotation_id, second.annotation_id)

    grouped: dict[int, list[Annotation]] = {}
    for annotation in annotations:
        grouped.setdefault(find(annotation.annotation_id), []).append(annotation)

    clusters = []
    for members in grouped.values():
        members.sort(key=lambda a: a.annotation_id)
        clusters.append(
            NoduleCluster(
                scan_id=info["scan_id"],
                patient_id=info["patient_id"],
                series_uid=info["series_uid"],
                annotations=members,
                grid=grid,
            )
        )
    clusters.sort(key=lambda c: c.nodule_uid)
    return clusters


def _cluster_context(scan_row, scan: Scan | None) -> dict:
    """Normalise a database row or manifest row into the three fields clustering needs."""
    def pick(*names, default=None):
        for name in names:
            if isinstance(scan_row, dict) and name in scan_row:
                return scan_row[name]
            if hasattr(scan_row, name):
                return getattr(scan_row, name)
        return default

    scan_id = pick("scan_id", "id")
    series_uid = str(pick("series_uid", "series_instance_uid", default="") or "")
    patient_id = str(pick("patient_id", default="") or "")
    if scan_id is None and scan is not None:
        scan_id = -1
    return {
        "scan_id": int(scan_id) if scan_id is not None else -1,
        "patient_id": patient_id,
        "series_uid": series_uid or (scan.series_uid if scan is not None else ""),
    }


def _shape_of(info: dict, scan: Scan | None) -> tuple[int, int, int]:
    if scan is not None:
        return scan.shape_zyx
    raise ValueError(
        "shape_zyx is required when no Scan is supplied: pass scan=<Scan> or shape_zyx="
    )


# --------------------------------------------------------------------- consensus mask


def consensus_mask(
    cluster: NoduleCluster,
    level: float = 0.5,
    *,
    shape_zyx: tuple[int, int, int] | None = None,
) -> tuple[np.ndarray, tuple[slice, slice, slice]]:
    """The mask at least ``level`` of the cluster's readers agree on, plus its bounding box.

    ``level=0.5`` with one reader is that reader's mask; with two readers either reader
    can include a voxel; with three it needs two. The threshold is inclusive.

    The consensus mask is stored on the cluster as ``voxel_mask`` and its bbox as
    ``bbox_zyx``, because both are needed for the table and for cropping later; recomputing
    them per caller would rasterize the same polygons repeatedly.
    """
    if not cluster.annotations:
        raise ValueError(f"cluster {cluster.nodule_uid} has no annotations")
    if not 0.0 < level <= 1.0:
        raise ValueError(f"level must be in (0, 1], got {level}")

    if shape_zyx is None:
        if cluster.voxel_mask is not None:
            shape_zyx = cluster.voxel_mask.shape
        else:
            raise ValueError("shape_zyx is required the first time a cluster is masked")

    votes = np.zeros(shape_zyx, dtype=np.uint16)
    for annotation in cluster.annotations:
        votes += reader_mask(annotation, shape_zyx, cluster.grid)

    needed = max(1, int(np.ceil(level * len(cluster.annotations))))
    mask = (votes >= needed).astype(np.uint8)

    cluster.voxel_mask = mask
    cluster.bbox_zyx = bounding_box(mask)
    return mask, cluster.bbox_zyx


def bounding_box(mask: np.ndarray) -> tuple[slice, slice, slice]:
    """Tight ``(z, y, x)`` slices around the nonzero part of a mask."""
    occupied = np.nonzero(mask)
    if not len(occupied[0]):
        return (slice(0, 0), slice(0, 0), slice(0, 0))
    return tuple(
        slice(int(axis.min()), int(axis.max()) + 1) for axis in occupied
    )  # type: ignore[return-value]


# --------------------------------------------------------------------------- labels


def resolve_labels(cluster: NoduleCluster) -> dict:
    """Solidity, calcification and the raw ratings for one lesion.

    Rules from ``ARCHITECTURE.md`` section 5.3, applied to the cluster:

    * solidity from the **median** texture rating: <= 1.5 GGO, 2.5-3.5 part-solid,
      >= 4.5 solid, anything between is a missing label (never snapped to a neighbour);
    * calcification by majority of the readers' ratings, where 6 means absent; a tie is a
      missing label.

    ``None`` is returned whenever the ratings cannot support a label, and callers must treat
    that as "exclude from that loss", not as negative.
    """
    textures = [a.texture for a in cluster.annotations if a.texture is not None]
    calcifications = [a.calcification for a in cluster.annotations if a.calcification is not None]

    median_texture = float(np.median(textures)) if textures else None
    return {
        "solidity": _solidity_of(median_texture),
        "calcification": _calcification_of(calcifications),
        "n_readers": cluster.n_readers,
        "median_texture": median_texture,
        "textures": textures,
        "calcifications": calcifications,
        "subtlety_median": _median_or_none([a.subtlety for a in cluster.annotations]),
        "malignancy_median": _median_or_none([a.malignancy for a in cluster.annotations]),
        "sphericity_median": _median_or_none([a.sphericity for a in cluster.annotations]),
        "margin_median": _median_or_none([a.margin for a in cluster.annotations]),
        "lobulation_median": _median_or_none([a.lobulation for a in cluster.annotations]),
        "spiculation_median": _median_or_none([a.spiculation for a in cluster.annotations]),
        "internal_structure_median": _median_or_none(
            [a.internal_structure for a in cluster.annotations]
        ),
    }


def _solidity_of(median_texture: float | None) -> str | None:
    if median_texture is None:
        return None
    if median_texture <= GGO_MAX:
        return "ggo"
    if PART_SOLID_MIN <= median_texture <= PART_SOLID_MAX:
        return "part_solid"
    if median_texture >= SOLID_MIN:
        return "solid"
    return None


def _calcification_of(ratings: list[int]) -> bool | None:
    present = sum(1 for r in ratings if 1 <= r <= CALCIFICATION_ABSENT - 1)
    absent = sum(1 for r in ratings if r == CALCIFICATION_ABSENT)
    if present == absent:
        return None
    return present > absent


def _median_or_none(values: list) -> float | None:
    clean = [v for v in values if v is not None]
    return float(np.median(clean)) if clean else None


# ------------------------------------------------------------------------ measures


def mask_measures(
    cluster: NoduleCluster, scan: Scan
) -> dict:
    """Centre in millimetres, equivalent diameter, and volume of the consensus mask.

    The centre is the centroid of the mask voxels converted to world millimetres through
    :func:`world_to_voxel_many`'s inverse, so it is in the same coordinates as a LUNA16
    annotation and can be compared with one directly (the step 04 gate does exactly that).

    Diameter is the **equivalent-sphere** diameter ``2 * (3V / 4pi)^(1/3)``. LUNA16 publishes
    the diameter of the enclosing sphere rather than this one, so the two differ by a factor
    that depends on shape; the gate allows a median absolute difference of 1.5 mm, which this
    measure meets -- measured, see ``MODEL.md``.
    """
    if cluster.voxel_mask is None:
        raise ValueError(f"cluster {cluster.nodule_uid} has no consensus mask yet")

    mask = cluster.voxel_mask
    voxels = int(np.count_nonzero(mask))
    voxel_volume = scan.voxel_volume_mm3
    volume = voxels * voxel_volume
    diameter = float(2.0 * (3.0 * volume / (4.0 * np.pi)) ** (1.0 / 3.0)) if voxels else 0.0

    occupied = np.nonzero(mask)
    center_zyx = np.asarray([axis.mean() for axis in occupied], dtype=np.float64)
    center_xyz = _voxel_zyx_to_world(scan, center_zyx)

    return {
        "center_xyz_mm": tuple(float(v) for v in center_xyz),
        "diameter_mm": diameter,
        "volume_mm3": float(volume),
        "n_voxels": voxels,
    }


def _voxel_zyx_to_world(scan: Scan, zyx: np.ndarray) -> np.ndarray:
    """Voxel index to world millimetres, using the scan's own affine."""
    affine = scan.affine
    return affine[:3, :3] @ np.asarray(zyx, dtype=np.float64) + affine[:3, 3]


def luna_center_in_scan(scan: Scan, center_xyz_mm) -> np.ndarray:
    """A world point in scan voxel indices, ``(z, y, x)``, so masks and LUNA16 agree."""
    return world_to_voxel_many(scan, np.asarray(center_xyz_mm, dtype=np.float64).reshape(1, 3))[0]


def build_nodule_rows(*args, **kwargs):
    """Build the nodule table. Re-exported so ``lidc.build_nodule_table`` works as documented.

    The implementation lives in :mod:`lungscope.data.build_nodules` because it needs pandas and
    the DICOM reader, which this module deliberately does not import at module level. The
    documented name is kept here so ``STEPS.md`` stays accurate.
    """
    from lungscope.data.build_nodules import build_nodule_table  # noqa: PLC0415

    return build_nodule_table(*args, **kwargs)


#: STEPS.md names this function on `lidc`; keep the documented spelling.
build_nodule_table = build_nodule_rows
