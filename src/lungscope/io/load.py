"""Reading a scan into one :class:`~lungscope.io.geometry.Scan`.

Two input formats, one output structure:

* ``dicom`` -- a folder of slices (possibly nested), or a ``.zip`` of one;
* ``mhd`` -- a MetaImage ``.mhd`` header plus its ``.raw`` payload, as LUNA16 ships.

Rules that matter (``ARCHITECTURE.md`` section 4):

* rescale slope/intercept are applied exactly once, and the result is ``int16`` HU;
* slices are ordered by anatomical position, never by filename;
* irregular spacing raises ``BadGeometry`` instead of silently producing a sheared
  volume;
* the returned spacing/origin/direction are patient geometry, so voxels from this scan
  map back to millimetres through :mod:`lungscope.io.geometry`.
"""

from __future__ import annotations

import io
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from lungscope.errors import BadGeometry, ScanReadError, UnsupportedInput
from lungscope.io.geometry import Scan, check_regular_spacing

DICOM_SUFFIXES = (".dcm", ".ima", ".dicom")
MHD_SUFFIXES = (".mhd",)
ZIP_SUFFIXES = (".zip",)

MAGIC_OFFSET = 128
MAGIC = b"DICM"
MAGIC_END = MAGIC_OFFSET + len(MAGIC)

# DICOM attribute -> key in `Scan.meta`. Everything else is dropped to keep meta small.
META_TAGS = {
    "Manufacturer": "manufacturer",
    "ManufacturerModelName": "model",
    "ConvolutionKernel": "kernel",
    "SliceThickness": "slice_thickness",
    "KVP": "kvp",
    "SeriesDescription": "series_description",
}


# ===================================================================== format


def detect_format(path) -> str:
    """Return ``"dicom"`` or ``"mhd"`` for a path, or raise ``UnsupportedInput``."""
    path = Path(path)
    if not path.exists():
        raise UnsupportedInput(f"no such path: {path}")

    if path.is_file():
        suffix = path.suffix.lower()
        if suffix in MHD_SUFFIXES:
            return "mhd"
        if suffix in ZIP_SUFFIXES:
            return _format_of_zip(path)
        if suffix in DICOM_SUFFIXES or _has_magic(path):
            return "dicom"
        raise UnsupportedInput(f"not a DICOM series or MetaImage: {path.name}")

    files = [p for p in path.iterdir() if p.is_file()]
    if any(p.suffix.lower() in MHD_SUFFIXES for p in files):
        return "mhd"
    if any(_is_dicom_candidate(p) for p in path.rglob("*") if p.is_file()):
        return "dicom"
    raise UnsupportedInput(f"directory holds no DICOM series or MetaImage: {path}")


def _is_dicom_candidate(path: Path) -> bool:
    return path.suffix.lower() in DICOM_SUFFIXES or _has_magic(path)


def _has_magic(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            head = handle.read(MAGIC_END)
    except OSError:
        return False
    return len(head) >= MAGIC_END and head[MAGIC_OFFSET:MAGIC_END] == MAGIC


def _format_of_zip(path: Path) -> str:
    try:
        with zipfile.ZipFile(path) as archive:
            infos = [i for i in archive.infolist() if not i.is_dir()]
            names = [i.filename.lower() for i in infos]
            if any(name.endswith(MHD_SUFFIXES) for name in names):
                return "mhd"
            if any(name.endswith(DICOM_SUFFIXES) for name in names):
                return "dicom"
            for info in infos:
                if info.file_size < MAGIC_END:
                    continue
                head = archive.read(info.filename)[:MAGIC_END]
                if head[MAGIC_OFFSET:MAGIC_END] == MAGIC:
                    return "dicom"
    except zipfile.BadZipFile as exc:
        raise UnsupportedInput(f"{path.name} is not a readable zip archive") from exc
    raise UnsupportedInput(f"{path.name} holds neither a DICOM series nor a MetaImage")


# ======================================================================= load


def load_scan(path) -> Scan:
    """Read a DICOM series or a MetaImage pair into a :class:`Scan`.

    ``path`` may be a DICOM folder, a ``.dcm`` file, a ``.zip``, or a ``.mhd``.
    """
    fmt = detect_format(path)
    return _load_mhd(Path(path)) if fmt == "mhd" else _load_dicom(Path(path))


# `format_of` was the earlier name; kept as an alias so no caller has to guess.
format_of = detect_format


# ======================================================================== mhd


def _load_mhd(path: Path) -> Scan:
    """Read a MetaImage pair. SimpleITK owns this format, so it does the parsing."""
    import SimpleITK as sitk

    header = path
    if path.suffix.lower() in ZIP_SUFFIXES:
        header = _extract_zip(path)
    elif path.is_dir():
        headers = sorted(p for p in path.iterdir() if p.suffix.lower() in MHD_SUFFIXES)
        if not headers:
            raise UnsupportedInput(f"no .mhd in {path}")
        header = headers[0]

    try:
        image = sitk.ReadImage(str(header))
    except RuntimeError as exc:
        raise ScanReadError(f"SimpleITK could not read {header.name}: {exc}") from exc

    array = np.asarray(sitk.GetArrayFromImage(image), dtype=np.float64)
    if array.ndim != 3:
        raise BadGeometry(f"expected a 3-D volume, got shape {array.shape}")

    spacing_xyz = tuple(float(v) for v in image.GetSpacing())
    origin_xyz = tuple(float(v) for v in image.GetOrigin())
    direction = np.asarray(image.GetDirection(), dtype=np.float64).reshape(3, 3)

    series_uid = _read_sitk_metadata(image, "0008|0018")

    return Scan(
        array=np.rint(array).astype(np.int16),
        spacing_xyz=spacing_xyz,
        origin_xyz=origin_xyz,
        direction=direction,
        series_uid=series_uid,
        source_format="mhd",
        meta={"manufacturer": "", "kernel": "", "slice_thickness": float(spacing_xyz[2])},
        path=str(header),
    )


def _read_sitk_metadata(image, key: str) -> str:
    """One meta-data entry, or ``""``. SimpleITK raises when the key is absent."""
    try:
        if not image.HasMetaDataKey(key):
            return ""
        return str(image.GetMetaData(key) or "").strip()
    except (AttributeError, RuntimeError):
        return ""


def _extract_zip(path: Path) -> Path:
    """Extract a MetaImage archive safely and return the header path."""
    destination = Path(tempfile.mkdtemp(prefix="lungscope_mhd_"))
    try:
        with zipfile.ZipFile(path) as archive:
            for info in archive.infolist():
                if info.is_dir():
                    continue
                if info.filename.startswith("/") or ".." in info.filename.split("/"):
                    raise UnsupportedInput(f"unsafe path in archive: {info.filename}")
                name = Path(info.filename).name
                if name:
                    (destination / name).write_bytes(archive.read(info.filename))
    except zipfile.BadZipFile as exc:
        raise UnsupportedInput(f"{path.name} is not a readable zip archive") from exc
    headers = sorted(destination.glob("*.mhd"))
    if not headers:
        raise UnsupportedInput(f"{path.name} holds no .mhd")
    return headers[0]


# ====================================================================== dicom


def _drop_exact_duplicate_slices(datasets: list, positions: np.ndarray, normal: np.ndarray):
    """Remove slices that repeat another slice's position *and* pixel data exactly.

    A repeated ``ImagePositionPatient`` has two very different causes, and only one of them
    may be repaired:

    * the same acquisition copied twice -- identical pixels. Dropping the copy is lossless:
      the volume is byte-for-byte the same, because the removed plane is the same plane
      carrying the same data. This is the one case repaired here.
    * two different acquisitions sharing one series UID -- the pixels differ. Nothing says
      which position is wrong, so recovering either one would be inventing geometry. Those
      slices are kept and :func:`check_regular_spacing` still raises, which is what lets step
      03 record the series instead of silently shearing it.

    Returns ``(kept_datasets, kept_positions, dropped_count)``.
    """
    projected = positions @ (normal / np.linalg.norm(normal))
    order = np.argsort(projected, kind="stable")
    # Positions are grouped at 1e-3 mm, far finer than any real slice gap (>= 0.45 mm).
    buckets: dict[int, list[int]] = {}
    kept: list[int] = []
    for index in order:
        key = int(round(float(projected[index]) * 1e3))
        duplicate = next(
            (
                other
                for other in buckets.get(key, ())
                if np.array_equal(datasets[index].pixel_array, datasets[other].pixel_array)
            ),
            None,
        )
        if duplicate is not None:
            continue
        buckets.setdefault(key, []).append(index)
        kept.append(index)
    return [datasets[i] for i in kept], positions[kept], len(order) - len(kept)


def _load_dicom(path: Path) -> Scan:
    """Read DICOM slices, ordered by position along the slice normal."""
    slices = _dicom_slices(path)
    if not slices:
        raise UnsupportedInput(f"no readable DICOM slices in {path}")

    first = slices[0]
    if int(getattr(first, "Rows", 0)) <= 0 or int(getattr(first, "Columns", 0)) <= 0:
        raise ScanReadError("DICOM slice has no Rows/Columns")

    orientation = np.asarray(first.ImageOrientationPatient, dtype=np.float64)
    row_cosine = orientation[:3]
    column_cosine = orientation[3:]
    normal = np.cross(row_cosine, column_cosine)

    positions = np.asarray(
        [np.asarray(ds.ImagePositionPatient, dtype=np.float64) for ds in slices]
    )
    slices, positions, dropped = _drop_exact_duplicate_slices(slices, positions, normal)
    if dropped:
        # Recorded, not silent: the manifest's `error` column is where a repaired scan
        # explains itself, and `MODEL.md` lists the series this applies to.
        repaired = f"dropped {dropped} exactly duplicated slice(s)"
    else:
        repaired = ""
    order, spacing_z = check_regular_spacing(positions, normal)
    slices = [slices[i] for i in order]
    positions = positions[order]

    spacing_row, spacing_col = (float(v) for v in first.PixelSpacing)

    array = np.empty((len(slices), int(first.Rows), int(first.Columns)), dtype=np.int16)
    for index, dataset in enumerate(slices):
        if (
            int(dataset.Rows) != int(first.Rows) or int(dataset.Columns) != int(first.Columns)
            or str(dataset.get("SeriesInstanceUID", "")) != str(first.get("SeriesInstanceUID", ""))
            or not np.allclose(np.asarray(dataset.ImageOrientationPatient, dtype=float), orientation)
            or not np.allclose(np.asarray(dataset.PixelSpacing, dtype=float), (spacing_row, spacing_col))
        ):
            raise BadGeometry("DICOM slices do not share a series and in-plane geometry")
        slope = float(getattr(dataset, "RescaleSlope", 1.0) or 1.0)
        intercept = float(getattr(dataset, "RescaleIntercept", 0.0) or 0.0)
        array[index] = np.rint(dataset.pixel_array.astype(np.float64) * slope + intercept).astype(np.int16)

    meta: dict = {}
    for attribute, key in META_TAGS.items():
        value = getattr(first, attribute, None)
        if value is None:
            continue
        meta[key] = float(value) if key == "slice_thickness" else str(value)
    meta.setdefault("slice_thickness", spacing_z)
    if repaired:
        meta["repair"] = repaired

    return Scan(
        array=array,
        spacing_xyz=(spacing_col, spacing_row, spacing_z),
        origin_xyz=tuple(float(v) for v in positions[0]),
        direction=np.column_stack([row_cosine, column_cosine, normal]),
        series_uid=str(getattr(first, "SeriesInstanceUID", "") or ""),
        source_format="dicom",
        meta=meta,
        path=str(path),
    )


def _dicom_slices(path: Path) -> list:
    """Every dataset under ``path`` that carries pixel data and patient geometry."""
    import pydicom

    if path.is_file() and path.suffix.lower() in ZIP_SUFFIXES:
        sources = (io.BytesIO(blob) for blob in _zip_payloads(path))
    elif path.is_file():
        sources = (path,)
    else:
        sources = (
            p
            for p in sorted(path.rglob("*"))
            if p.is_file() and not p.name.startswith(".") and _is_dicom_candidate(p)
        )

    datasets = []
    for source in sources:
        try:
            dataset = pydicom.dcmread(source, force=True)
        except Exception:  # noqa: BLE001 - one bad file must not abort the series
            continue
        if "PixelData" not in dataset:
            continue
        if not hasattr(dataset, "ImagePositionPatient"):
            raise BadGeometry("a slice has no ImagePositionPatient")
        if not hasattr(dataset, "ImageOrientationPatient"):
            raise BadGeometry("a slice has no ImageOrientationPatient")
        datasets.append(dataset)
    return datasets


def _zip_payloads(path: Path) -> list[bytes]:
    """Raw bytes of the DICOM-looking members of an archive, rejecting traversal."""
    payloads = []
    try:
        with zipfile.ZipFile(path) as archive:
            for info in archive.infolist():
                if info.is_dir():
                    continue
                if info.filename.startswith("/") or ".." in info.filename.split("/"):
                    raise UnsupportedInput(f"unsafe path in archive: {info.filename}")
                if info.file_size < MAGIC_END:
                    continue
                payload = archive.read(info.filename)
                if payload[MAGIC_OFFSET:MAGIC_END] == MAGIC:
                    payloads.append(payload)
    except zipfile.BadZipFile as exc:
        raise UnsupportedInput(f"{path.name} is not a readable zip archive") from exc
    return payloads
