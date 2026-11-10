"""The scan manifest: one row per CT scan, and the LUNA16 to LIDC-IDRI join.

Two datasets describe the same patients. LUNA16 ships `.mhd` volumes and calls a series by a
bare ``SeriesInstanceUID``; LIDC-IDRI ships DICOM and calls a patient ``LIDC-IDRI-0001``.
:func:`match_luna_to_lidc` is the only place those two namespaces are bridged, so no other
module has to know that they are the same data in different containers.

Design notes:

* A row is produced even when the scan cannot be read. ``readable`` and ``error`` carry the
  outcome, because silently dropping a bad scan hides it from every later step; the step 03
  gate asks for every scan to be readable, and that is only checkable if failures are rows.
* ``load_scan`` is only called when ``readable`` is still undecided and the caller asked for
  a deep scan, since opening 1,018 series takes minutes while listing them takes seconds.
* Paths are stored as absolute strings: the manifest is written on the instance and read
  there; resolving them against the repo would be wrong.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from lungscope.io.load import detect_format, load_scan
from lungscope.io.geometry import Scan

DICOM_DIR_RE = re.compile(r"^LIDC-IDRI-\d{4}$")

#: Columns promised to every consumer, in this order.
MANIFEST_COLUMNS = [
    "dataset",
    "patient_id",
    "study_uid",
    "series_uid",
    "path",
    "format",
    "n_slices",
    "spacing_x",
    "spacing_y",
    "spacing_z",
    "slice_thickness",
    "manufacturer",
    "manufacturer_model",
    "kernel",
    "has_xml",
    "xml_path",
    "n_annotations",
    "is_from_luna",
    "is_lidc",
    "has_segmentation",
    "slice_thickness_source",
    "conclusion",
    "readable",
    "error",
]


@dataclass
class Row:
    """One scan. Mutable because the reader fills fields in as it learns them."""

    dataset: str
    patient_id: str
    study_uid: str
    series_uid: str
    path: str
    format: str = ""
    n_slices: int = 0
    spacing_x: float = float("nan")
    spacing_y: float = float("nan")
    spacing_z: float = float("nan")
    slice_thickness: float = float("nan")
    manufacturer: str = ""
    manufacturer_model: str = ""
    kernel: str = ""
    has_xml: bool = False
    xml_path: str = ""
    n_annotations: int = 0
    is_from_luna: bool = False
    is_lidc: bool = False
    has_segmentation: bool = False
    slice_thickness_source: str = ""
    conclusion: str = ""
    readable: bool | None = None
    error: str = ""
    extra: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {column: getattr(self, column) for column in MANIFEST_COLUMNS}


def _as_frame(rows: list[Row]):
    import pandas as pd  # noqa: PLC0415 - imported lazily so the module imports without pandas

    frame = pd.DataFrame([row.as_dict() for row in rows], columns=MANIFEST_COLUMNS)
    for column in ("spacing_x", "spacing_y", "spacing_z", "slice_thickness"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["n_slices"] = pd.to_numeric(frame["n_slices"], errors="coerce").fillna(0).astype("int64")
    for column in ("has_xml", "is_from_luna", "is_lidc", "has_segmentation"):
        frame[column] = frame[column].fillna(False).astype(bool)
    return frame


def read_scan_into(row: Row) -> Row:
    """Open the scan and copy geometry and metadata onto the row.

    A failure is recorded, not raised: the gate counts unreadable scans and needs them named.
    """
    try:
        scan: Scan = load_scan(row.path)
    except Exception as exc:  # noqa: BLE001 - the contract is "never raise, record instead"
        row.readable = False
        row.error = f"{type(exc).__name__}: {exc}"
        return row

    row.format = scan.source_format or row.format
    row.n_slices = int(scan.array.shape[0])
    row.spacing_x, row.spacing_y, row.spacing_z = (float(v) for v in scan.spacing_xyz)
    row.manufacturer = str(scan.meta.get("manufacturer", "") or "")
    row.manufacturer_model = str(scan.meta.get("model", "") or "")
    row.kernel = str(scan.meta.get("kernel", "") or "")
    thickness = scan.meta.get("slice_thickness", row.spacing_z)
    try:
        row.slice_thickness = float(thickness)
    except (TypeError, ValueError):
        row.slice_thickness = row.spacing_z
    # A scan that needed a lossless repair reports it, so the count is visible in the
    # manifest rather than only in the reader's return value.
    repair = str(scan.meta.get("repair", "") or "")
    if repair:
        row.error = repair
    row.readable = True
    return row


def _lidc_series_folders(root: Path) -> dict[str, tuple[str, str, Path]]:
    """Map ``series_uid -> (patient_id, study_uid, folder)`` for a pylidc-style tree."""
    found: dict[str, tuple[str, str, Path]] = {}
    if not root.is_dir():
        return found
    for patient_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        if not DICOM_DIR_RE.match(patient_dir.name):
            continue
        for study_dir in sorted(p for p in patient_dir.iterdir() if p.is_dir()):
            for series_dir in sorted(p for p in study_dir.iterdir() if p.is_dir()):
                found[series_dir.name] = (patient_dir.name, study_dir.name, series_dir)
    return found


def _luna_series_headers(root: Path) -> dict[str, Path]:
    """Map ``series_uid -> .mhd path`` for a LUNA16 image folder."""
    found: dict[str, Path] = {}
    if not root.is_dir():
        return found
    for header in sorted(root.rglob("*.mhd")):
        found[header.stem] = header
    return found


def build_manifest(
    data_dir: Path | None = None,
    *,
    deep: bool = True,
    luna_images: Path | None = None,
    lidc_root: Path | None = None,
    xml_root: Path | None = None,
) -> "object":
    """One row per scan for both datasets, with geometry filled by opening each scan."""
    from lungscope.settings import get_settings  # noqa: PLC0415

    settings = get_settings()
    data_dir = Path(data_dir) if data_dir else settings.data_dir
    luna_images = Path(luna_images) if luna_images else (data_dir / "raw" / "luna16" / "images")
    lidc_root = Path(lidc_root) if lidc_root else (data_dir / "raw" / "lidc_idri")
    xml_root = Path(xml_root) if xml_root else (data_dir / "raw" / "lidc_idri_xml")

    rows: list[Row] = []

    # ---- LIDC-IDRI: one row per series folder -------------------------------
    for series_uid, (patient_id, study_uid, folder) in _lidc_series_folders(lidc_root).items():
        xml_candidates = list(xml_root.rglob(f"{patient_id}.xml")) if xml_root.is_dir() else []
        row = Row(
            dataset="lidc_idri",
            patient_id=patient_id,
            study_uid=study_uid,
            series_uid=series_uid,
            path=str(folder),
            format="dicom",
            has_xml=bool(xml_candidates),
            xml_path=str(xml_candidates[0]) if xml_candidates else "",
            is_lidc=True,
        )
        rows.append(read_scan_into(row) if deep else row)

    # ---- LUNA16: one row per .mhd -------------------------------------------
    for series_uid, header in _luna_series_headers(luna_images).items():
        row = Row(
            dataset="luna16",
            patient_id="",  # filled by match_luna_to_lidc
            study_uid="",
            series_uid=series_uid,
            path=str(header),
            format="mhd",
            is_from_luna=True,
        )
        rows.append(read_scan_into(row) if deep else row)

    return _as_frame(rows)


def match_luna_to_lidc(manifest):
    """Add ``patient_id`` to LUNA16 rows by joining on ``series_uid``.

    LUNA16 and LIDC-IDRI are the same scans in two containers, so the series UID is the join
    key. Rows that find no partner keep an empty ``patient_id`` and get
    ``conclusion = "no LIDC series with this uid"`` rather than being silently dropped: the
    step 03 gate asks for 100 % matching, and a count of misses is how it is checked.
    """
    import pandas as pd  # noqa: PLC0415

    frame = manifest.copy()
    for column in ("patient_id", "conclusion", "is_from_luna", "is_lidc"):
        if column not in frame:
            frame[column] = "" if column != "conclusion" else ""
    frame["patient_id"] = frame["patient_id"].fillna("").astype(str)

    lidc = frame[frame["is_lidc"] & (frame["patient_id"] != "")]
    by_uid = dict(zip(lidc["series_uid"], lidc["patient_id"], strict=False))

    def resolve(row) -> str:
        patient = str(row["patient_id"] or "")
        if patient:
            return patient
        return by_uid.get(str(row["series_uid"]), "")

    frame["patient_id"] = frame.apply(resolve, axis=1)

    is_luna = frame["is_from_luna"].astype(bool)
    unmatched = is_luna & (frame["patient_id"] == "")
    frame.loc[unmatched, "conclusion"] = "no LIDC series with this uid"
    frame.loc[is_luna & ~unmatched, "conclusion"] = "matched"
    return frame


def merge_luna_annotations(manifest, annotations):
    """Attach ``n_annotations`` per series from the LUNA16 annotations CSV."""
    frame = manifest.copy()
    counts = (
        annotations.groupby("seriesuid").size().rename("count").reset_index()
        if len(annotations)
        else annotations.assign(seriesuid=[], count=[])
    )
    lookup = dict(zip(counts["seriesuid"], counts["count"], strict=False))
    frame["n_annotations"] = frame["series_uid"].map(lookup).fillna(0).astype("int64")
    return frame


def save_manifest(manifest, path: Path) -> Path:
    """Write the manifest as parquet, creating the folder. Gitignored via ``data/``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_parquet(path, index=False)
    return path


def load_manifest(path: Path):
    import pandas as pd  # noqa: PLC0415

    return pd.read_parquet(path)


def _same_geometry(a: Scan, b: Scan, tolerance_mm: float = 1.0) -> tuple[bool, float]:
    """Compare a LUNA16 and a LIDC volume: shape equal, centres within ``tolerance_mm``.

    The centre voxel is compared in world millimetres, not index space, because the two
    containers carry different origins and thicknesses and an index comparison would pass
    for two scans that are not the same physical volume.
    """
    from lungscope.io.geometry import voxel_to_world  # noqa: PLC0415

    if a.array.shape != b.array.shape:
        return False, float("inf")
    centre = np.asarray(a.array.shape, dtype=np.float64) / 2.0
    za, ya, xa = centre
    za_b, ya_b, xa_b = centre
    pa = voxel_to_world(a, np.array([[za, ya, xa]]))[0]
    pb = voxel_to_world(b, np.array([[za_b, ya_b, xa_b]]))[0]
    distance = float(np.linalg.norm(pa - pb))
    return distance <= tolerance_mm, distance


def compare_luna_to_lidc(luna_header: Path, lidc_folder: Path) -> dict:
    """Read both volumes and report whether they are the same physical scan."""
    luna = load_scan(luna_header)
    lidc = load_scan(lidc_folder)
    same_shape = luna.array.shape == lidc.array.shape
    same_position, distance = _same_geometry(luna, lidc)
    return {
        "luna": str(luna_header),
        "lidc": str(lidc_folder),
        "luna_shape": list(luna.array.shape),
        "lidc_shape": list(lidc.array.shape),
        "luna_spacing": list(luna.spacing_xyz),
        "lidc_spacing": list(lidc.spacing_xyz),
        "same_shape": same_shape,
        "center_distance_mm": distance,
        "ok": bool(same_shape and same_position),
    }
