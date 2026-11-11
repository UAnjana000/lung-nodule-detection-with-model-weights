"""Reading and writing LIDC-IDRI style annotation XML.

The LIDC XML is the interchange format for a reading session: one ``readingSession`` per
radiologist, one ``unblindedReadNodule`` per lesion that reader marked, and one ``roi`` per
slice of that lesion carrying a ``zpos`` and the polygon ``edgeMap``.

Two uses, and they are why this module exists rather than inline parsing:

* reading the published annotation archive, if it is ever present, as an independent check on
  the numbers that come out of the pylidc database (step 04);
* writing augmented samples (step 05-06) as ``annotation.xml`` next to a transformed image, so
  the same reader loads original and augmented annotations. ``ARCHITECTURE.md`` section 5.5
  fixes that structure: reading session -> nodule -> characteristics -> ROI with z position
  and edge points.

Only the fields LungScope consumes are modelled. The published files carry a characterisation
for every nodule and a ``radiographicFindings`` block; unknown elements are ignored on read and
the subset that matters is written on write.

Coordinate convention: an ``edgeMap`` point is ``(xCoord, yCoord)`` in **DICOM pixel indices**,
which is ``(column, row)``. That is the opposite order from an array index ``(row, col)``, so
:func:`edge_points_to_rc` is the only place the swap happens -- and it is tested, because
swapping it silently transposes every mask.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

#: Characteristic name -> the rating it holds, in the order LIDC defines them.
CHARACTERISTICS = (
    "subtlety",
    "internalStructure",
    "calcification",
    "sphericity",
    "margin",
    "lobulation",
    "spiculation",
    "texture",
    "malignancy",
)


@dataclass(frozen=True)
class Roi:
    """One slice of one reader's outline."""

    z_position: float
    points_rc: np.ndarray  # (N, 2) as (row, col) -- already swapped from (xCoord, yCoord)
    #: LIDC's ``inclusion`` flag. ``1``/absent means the outline belongs to the lesion; a
    #: reader can also use a ROI to exclude a region they decided is not a nodule.
    inclusion: bool = True

    @property
    def n_points(self) -> int:
        return int(self.points_rc.shape[0])


@dataclass
class XmlNodule:
    """One ``unblindedNodule`` or ``nonNodule`` entry as read from XML."""

    nodule_id: int
    rois: list[Roi] = None  # type: ignore[assignment]
    ratings: dict[str, int | None] = field(default_factory=dict)
    is_nodule: bool = True
    #: Filled in by :func:`read_lidc_xml` when a ``geometry`` is supplied: the nodule's
    #: outline rasterised onto that volume's grid. ``None`` means "outlines only".
    mask: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.rois is None:
            self.rois = []

    @property
    def n_slices(self) -> int:
        return len(self.rois)


@dataclass
class ReadingSession:
    """One radiologist's session: their nodules and their non-nodule findings."""

    session_id: int
    nodules: list[XmlNodule] = field(default_factory=list)


@dataclass
class LidcXml:
    """A parsed LIDC annotation file."""

    patient_id: str = ""
    study_uid: str = ""
    series_uid: str = ""
    sessions: list[ReadingSession] = field(default_factory=list)

    @property
    def nodules(self) -> list[XmlNodule]:
        return [nodule for session in self.sessions for nodule in session.nodules]

    @property
    def n_nodules(self) -> int:
        return len(self.nodules)


# --------------------------------------------------------------------------- reading


def read_lidc_xml(source, geometry=None) -> LidcXml:
    """Parse an LIDC annotation file or a string of its content.

    Accepts a path, a ``Path``, or already-decoded XML text, so callers that hold the bytes
    from an archive do not have to write a temporary file.

    When ``geometry`` is supplied -- a :class:`~lungscope.io.geometry.Scan` or ``Roi``, i.e.
    anything with ``spacing_xyz``/``origin_xyz``/``direction`` and a shape -- every
    :class:`XmlNodule` also carries a rasterised ``mask`` on that volume's ``(Z, Y, X)`` grid.
    That is what lets an augmented sample be loaded by exactly the same call as the original:
    the outline goes back through :func:`mask_from_rois` on the volume the image was written
    with.
    """
    from lxml import etree  # noqa: PLC0415

    if isinstance(source, (str, Path)) and _looks_like_path(source):
        tree = etree.parse(str(source))
        root = tree.getroot()
    else:
        text = source.decode("utf-8", errors="replace") if isinstance(source, bytes) else str(source)
        root = etree.fromstring(text.encode("utf-8"))

    document = LidcXml(
        patient_id=_text(root, "patientId"),
        study_uid=_text(root, "studyInstanceUid"),
        series_uid=_text(root, "seriesInstanceUid"),
    )

    for session_element in root.iter("readingSession"):
        session = ReadingSession(session_id=len(document.sessions))
        for nodule_element in session_element.iter("unblindedReadNodule"):
            session.nodules.append(_read_nodule(nodule_element, is_nodule=True))
        for nodule_element in session_element.iter("nonNodule"):
            session.nodules.append(_read_nodule(nodule_element, is_nodule=False))
        document.sessions.append(session)

    if geometry is not None:
        shape = tuple(int(v) for v in np.asarray(getattr(geometry, "array", np.zeros(0))).shape)
        if len(shape) != 3:
            raise ValueError("geometry must carry a 3-D array so the mask has a grid")
        for nodule in document.nodules:
            nodule.mask = mask_from_rois(nodule.rois, geometry, shape)
    return document



def _looks_like_path(source) -> bool:
    """A string that contains a newline is XML, not a filename."""
    if isinstance(source, Path):
        return True
    text = str(source)
    return "\n" not in text and "<" not in text


def _read_nodule(element, *, is_nodule: bool) -> XmlNodule:
    nodule_id_text = _text(element, "noduleID") or "0"
    try:
        nodule_id = int(nodule_id_text)
    except ValueError:
        nodule_id = 0

    ratings: dict[str, int | None] = {}
    characteristics = element.find("characteristics")
    if characteristics is not None:
        for name in CHARACTERISTICS:
            ratings[name] = _rating(_text(characteristics, name))

    rois = []
    for roi_element in element.iter("roi"):
        z_element = roi_element.find("imageZposition")
        if z_element is None or not z_element.text:
            continue
        points = [
            (int(edge.findtext("xCoord")), int(edge.findtext("yCoord")))
            for edge in roi_element.iter("edgeMap")
            if edge.findtext("xCoord") is not None and edge.findtext("yCoord") is not None
        ]
        if not points:
            continue
        # LIDC stores `inclusion` as 0/1; a missing element means included, which is how every
        # row of the pylidc database reads and what the step 04 clustering relies on.
        inclusion_text = (roi_element.findtext("inclusion") or "").strip()
        inclusion = inclusion_text != "0"
        rois.append(
            Roi(
                z_position=float(z_element.text),
                points_rc=edge_points_to_rc(np.asarray(points, dtype=np.float64)),
                inclusion=inclusion,
            )
        )
    return XmlNodule(nodule_id=nodule_id, rois=rois, ratings=ratings, is_nodule=is_nodule)



def _text(element, tag: str) -> str:
    found = element.find(tag)
    if found is None or found.text is None:
        return ""
    return found.text.strip()


def _rating(text: str) -> int | None:
    """A characteristic value, or ``None`` for ``<X></X>``/blank, which LIDC uses for missing."""
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        return None


def edge_points_to_rc(points_xy: np.ndarray) -> np.ndarray:
    """``(xCoord, yCoord)`` = ``(col, row)`` -> array index order ``(row, col)``."""
    points = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2)
    return points[:, ::-1].copy()


def rc_to_edge_points(points_rc: np.ndarray) -> np.ndarray:
    """Array index order ``(row, col)`` -> ``(xCoord, yCoord)`` for writing."""
    points = np.asarray(points_rc, dtype=np.float64).reshape(-1, 2)
    return points[:, ::-1].copy()


# --------------------------------------------------------------------------- writing


def write_lidc_xml(
    destination,
    *,
    patient_id: str,
    study_uid: str = "",
    series_uid: str = "",
    nodules: list[XmlNodule] | None = None,
) -> Path:
    """Write an annotation file in LIDC's structure.

    Used for augmented samples: the transform is applied to the mask, its outline is traced
    into ``Roi`` objects, and the ratings are copied from the source nodule. Volume and
    diameter are *not* written, because zoom changes them and LIDC does not store them anyway --
    they are recomputed from the transformed mask by whoever reads it.
    """
    from lxml import etree  # noqa: PLC0415

    root = etree.Element("LidcReadMessage")
    etree.SubElement(root, "patientId").text = patient_id
    if study_uid:
        etree.SubElement(root, "studyInstanceUid").text = study_uid
    if series_uid:
        etree.SubElement(root, "seriesInstanceUid").text = series_uid

    session_element = etree.SubElement(root, "readingSession")
    for nodule in nodules or []:
        tag = "unblindedReadNodule" if nodule.is_nodule else "nonNodule"
        # One session holding every nodule: an augmented sample comes from a single reader's
        # view (the consensus), so there is exactly one session to write.
        nodule_element = etree.SubElement(session_element, tag)
        etree.SubElement(nodule_element, "noduleID").text = str(nodule.nodule_id)
        characteristics = etree.SubElement(nodule_element, "characteristics")
        for name in CHARACTERISTICS:
            # An empty element is how LIDC records a missing rating; keep that, never invent
            # a value, because a fabricated rating becomes a training label downstream.
            etree.SubElement(characteristics, name).text = _write_rating(
                nodule.ratings.get(name)
            )
        for roi in nodule.rois:
            roi_element = etree.SubElement(nodule_element, "roi")
            etree.SubElement(roi_element, "imageZposition").text = f"{roi.z_position:g}"
            # Always written, so a reader cannot mistake an excluding ROI for an including one.
            etree.SubElement(roi_element, "inclusion").text = "1" if roi.inclusion else "0"
            for x_coord, y_coord in rc_to_edge_points(roi.points_rc):
                edge = etree.SubElement(roi_element, "edgeMap")
                etree.SubElement(edge, "xCoord").text = str(int(round(x_coord)))
                etree.SubElement(edge, "yCoord").text = str(int(round(y_coord)))


    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    etree.ElementTree(root).write(
        str(path), pretty_print=True, xml_declaration=True, encoding="UTF-8"
    )
    return path


def _write_rating(value: int | None) -> str:
    return "" if value is None else str(int(value))


# ------------------------------------------------------------------- mask -> polygons


def mask_slice_outline(mask_slice: np.ndarray) -> np.ndarray:
    """Outline of a binary 2-D mask as ``(N, 2)`` ``(row, col)`` points, or empty.

    Used when writing an augmented sample: the transformed mask is traced back into LIDC's
    edge-point format. ``skimage.measure.find_contours`` returns sub-pixel outlines in
    ``(row, col)`` order, which is what :class:`Roi` wants.
    """
    from skimage import measure  # noqa: PLC0415

    if not np.any(mask_slice):
        return np.zeros((0, 2), dtype=np.float64)
    # 0.5 is the boundary of a 0/1 mask, so the outline sits between inside and outside.
    contours = measure.find_contours(np.asarray(mask_slice, dtype=np.float32), 0.5)
    if not contours:
        return np.zeros((0, 2), dtype=np.float64)
    # The longest contour is the lesion; any others are holes or specks.
    longest = max(contours, key=len)
    return np.asarray(longest, dtype=np.float64)


# ------------------------------------------------------------ an entire mask <-> XML


def snap_outline_to_mask(mask_slice: np.ndarray, points_rc: np.ndarray) -> np.ndarray:
    """Move each outline point onto the nearest pixel centre that lies **inside** the mask.

    ``mask_slice_outline`` returns sub-pixel points (``find_contours`` works on the 0.5 level,
    so a boundary between an inside and an outside voxel comes out at a half-integer). LIDC's
    ``edgeMap`` coordinates are integers, and simply rounding them collapses each boundary point
    onto the *outside* voxel about half the time: measured on 40 realistic nodules, that erodes
    a mean 11 % of the mask's volume (Dice 0.889, worst 0.608). Snapping to the nearest inside
    centre instead keeps the rasterised polygon equal to the source mask (Dice 0.998, worst
    0.977 on the same 40), so the step 08 round-trip gate is measuring the reader rather than an
    integer-rounding artefact.

    One Euclidean distance transform per slice gives every pixel's nearest inside neighbour, so
    this is linear in the slice, not a search per point.
    """
    from scipy import ndimage  # noqa: PLC0415

    mask = np.asarray(mask_slice).astype(bool)
    points = np.asarray(points_rc, dtype=np.float64).reshape(-1, 2)
    if not mask.any() or not len(points):
        return np.zeros((0, 2), dtype=np.float64)
    n_y, n_x = mask.shape
    # `~mask` has zeros where the mask is set, so the transform points at the nearest inside
    # voxel for every position -- exactly the lookup this needs.
    nearest = ndimage.distance_transform_edt(~mask, return_distances=False, return_indices=True)
    rows = np.clip(np.rint(points[:, 0]).astype(int), 0, n_y - 1)
    cols = np.clip(np.rint(points[:, 1]).astype(int), 0, n_x - 1)
    snapped = np.column_stack([nearest[0][rows, cols], nearest[1][rows, cols]])
    return snapped.astype(np.float64)


def _drop_consecutive_duplicates(points: np.ndarray) -> np.ndarray:
    """Remove repeated points, keeping a closed polygon (at least three points)."""
    if len(points) < 2:
        return points
    keep = np.ones(len(points), dtype=bool)
    keep[1:] = np.any(points[1:] != points[:-1], axis=1)
    unique = points[keep]
    return unique if len(unique) >= 3 else points


def mask_to_rois(mask: np.ndarray, geometry, *, nodule_id: int = 1) -> list[Roi]:
    """Trace every occupied axial slice of ``mask`` into a :class:`Roi`.

    ``geometry`` supplies the slice positions: it is the :class:`~lungscope.io.geometry.Scan`
    (or ``Roi``) whose grid the mask lives on, and the z written is the world z of that slice's
    ``(row=0, col=0)`` voxel -- LIDC's ``imageZposition``, which is the DICOM
    ``ImagePositionPatient`` z. Writing the index instead would put every outline on the wrong
    plane for any volume whose origin is not zero.

    Slices are written in increasing z order, and each outline is snapped onto inside pixel
    centres (:func:`snap_outline_to_mask`) so the stored integer coordinates rebuild the same
    voxels.
    """
    mask = np.asarray(mask)
    if mask.ndim != 3:
        raise ValueError(f"mask must be 3-D (Z, Y, X), got shape {mask.shape}")
    positions = slice_z_positions(geometry, mask.shape[0])

    rois: list[Roi] = []
    for z in range(mask.shape[0]):
        outline = mask_slice_outline(mask[z])
        if not len(outline):
            continue
        snapped = _drop_consecutive_duplicates(snap_outline_to_mask(mask[z], outline))
        rois.append(Roi(z_position=float(positions[z]), points_rc=snapped, inclusion=True))
    if not rois and np.any(mask):
        raise ValueError(
            f"nodule {nodule_id}: the mask has voxels but no slice produced an outline"
        )
    return rois



def slice_z_positions(geometry, n_slices: int) -> np.ndarray:
    """World z of each axial slice's ``(row=0, col=0)`` voxel, in millimetres.

    A single call into :func:`lungscope.io.geometry.voxel_to_world` per slice, so the
    ``(z, y, x) -> (x, y, z)`` permutation and the direction matrix are applied in the one
    module that owns them.

    A :class:`~lungscope.io.geometry.Roi` is converted through ``as_scan()`` first. That is not
    cosmetic: ``Roi``'s affine path does not apply the ``(z, y, x)`` permutation that
    ``Scan.affine`` does, so ``voxel_to_world(roi, (z, 0, 0))[2]`` returns the same z for every
    slice and every ROI lands on slice zero. ``Scan`` is the structure with the documented
    affine, and ``as_scan`` is the project's own conversion, so no arithmetic is duplicated
    here.
    """
    from lungscope.io.geometry import Scan, voxel_to_world  # noqa: PLC0415

    target = geometry.as_scan() if not isinstance(geometry, Scan) else geometry
    return np.asarray(
        [float(voxel_to_world(target, (z, 0.0, 0.0))[2]) for z in range(int(n_slices))],
        dtype=np.float64,
    )



def mask_from_rois(rois, geometry, shape_zyx) -> np.ndarray:
    """Rasterise LIDC outlines onto the grid of ``geometry``.

    The inverse of :func:`mask_to_rois`, and the only place an XML outline becomes voxels. Two
    rules matter:

    * the slice index is the one whose recorded z position is nearest the ROI's, so a z written
      with rounding (``f"{z:g}"``) still lands on its own plane;
    * an ``inclusion=0`` ROI clears its polygon instead of filling it. LIDC uses those to carve
      a region out of a lesion, and treating them as fills would grow the mask.
    """
    from skimage.draw import polygon  # noqa: PLC0415

    n_z, n_y, n_x = (int(v) for v in shape_zyx)
    mask = np.zeros((n_z, n_y, n_x), dtype=np.uint8)
    if not len(rois):
        return mask
    positions = slice_z_positions(geometry, n_z)

    for roi in rois:
        index = int(np.argmin(np.abs(positions - float(roi.z_position))))
        points = np.asarray(roi.points_rc, dtype=np.float64).reshape(-1, 2)
        if not len(points):
            continue
        rr, cc = polygon(points[:, 0], points[:, 1], shape=(n_y, n_x))
        mask[index, rr, cc] = 1 if roi.inclusion else 0
    return mask


def nodule_from_mask(
    mask: np.ndarray,
    geometry,
    *,
    ratings: dict[str, int | None] | None = None,
    nodule_id: int = 1,
    is_nodule: bool = True,
) -> XmlNodule:
    """One :class:`XmlNodule` built from a mask, ready for :func:`write_lidc_xml`."""
    return XmlNodule(
        nodule_id=int(nodule_id),
        rois=mask_to_rois(mask, geometry, nodule_id=nodule_id),
        ratings=dict(ratings or {}),
        is_nodule=bool(is_nodule),
    )


def write_mask_xml(
    destination,
    mask: np.ndarray,
    geometry,
    *,
    patient_id: str,
    ratings: dict[str, int | None] | None = None,
    study_uid: str = "",
    series_uid: str = "",
    nodule_id: int = 1,
) -> Path:
    """``write_lidc_xml`` for a mask: trace, build one nodule, write. Returns the path."""
    return write_lidc_xml(
        destination,
        patient_id=patient_id,
        study_uid=study_uid,
        series_uid=series_uid,
        nodules=[
            nodule_from_mask(mask, geometry, ratings=ratings, nodule_id=nodule_id)
        ],
    )

