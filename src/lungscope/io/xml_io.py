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


def read_lidc_xml(source) -> LidcXml:
    """Parse an LIDC annotation file or a string of its content.

    Accepts a path, a ``Path``, or already-decoded XML text, so callers that hold the bytes
    from an archive do not have to write a temporary file.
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
        rois.append(
            Roi(
                z_position=float(z_element.text),
                points_rc=edge_points_to_rc(np.asarray(points, dtype=np.float64)),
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
