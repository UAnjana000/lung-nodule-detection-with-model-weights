"""Step 03 local gate: the downloader and manifest contracts, checked without the datasets.

These do not need the GPU, the filesystem or 125 GB of DICOM: they check the parts of step 03
that are pure code -- URL construction, MD5 verification, zip-traversal rejection, resumable
download behaviour, and the manifest's column contract and LUNA16-to-LIDC join.

The dataset assertions themselves (`tests/step03/remote`) run on the instance where the data
lives.

Every test maps to a line of `STEPS.md` step 03 or to a rule in `JARVIS.md`.
"""

from __future__ import annotations

import hashlib
import sys
import zipfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

SCRIPTS = REPO_ROOT / "scripts"


# ============================================================ download safeguards


def _load_script(name: str):
    """Import a script from `scripts/` as a module (they are not a package).

    The module has to be registered in ``sys.modules`` before execution: ``@dataclass``
    resolves string annotations through ``sys.modules[cls.__module__]`` and crashes on a
    module that the import machinery never recorded.
    """
    import importlib.util

    path = SCRIPTS / name
    module_name = f"_step03_script_{path.stem}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    return module


def test_download_scripts_exist() -> None:
    """STEPS.md step 03.1 names three downloader scripts."""
    for name in ("download_luna16.py", "download_lidc.py", "download_bundle.py"):
        assert (SCRIPTS / name).is_file(), f"missing scripts/{name}"


def test_luna16_urls_are_the_zenodo_records() -> None:
    """JARVIS.md: the images and CSVs come from the official Zenodo records, not a guess."""
    module = _load_script("download_luna16.py")
    assert module.RECORD_1 == 3723295, "LUNA16 part 1/2 record id"
    assert module.RECORD_2 == 4121926, "LUNA16 part 2/2 record id"

    for asset in module.CSVS:
        assert "zenodo.org/records/" in asset.url, asset.url
    assert "subset0.zip" in module.SUBSET0.url
    # STEPS.md 03 says subset0 only; the other subsets are the LIDC data already fetched.
    names = {asset.name for asset in (*module.CSVS, module.SUBSET0)}
    extra = {n for n in names if n.startswith("subset") and n != "subset0.zip"}
    assert not extra, f"only subset0 may be downloaded, found {extra}"


def test_every_luna16_asset_has_a_checksum() -> None:
    """The task says verify integrity; an empty checksum would make that a no-op."""
    module = _load_script("download_luna16.py")
    for asset in (*module.CSVS, module.SUBSET0):
        assert len(asset.md5) == 32, f"{asset.name} has no 32-char md5"
        assert all(c in "0123456789abcdef" for c in asset.md5), f"{asset.name} md5 not hex"


def test_md5_of_matches_hashlib(tmp_path: Path) -> None:
    """The verifier must actually compute MD5 of the file, not of the path."""
    module = _load_script("download_luna16.py")
    target = tmp_path / "blob.bin"
    payload = b"lungscope" * 1000
    target.write_bytes(payload)
    assert module.md5_of(target) == hashlib.md5(payload).hexdigest()  # noqa: S324


def test_unpack_rejects_path_traversal(tmp_path: Path) -> None:
    """An archive member may not escape the target folder."""
    module = _load_script("download_luna16.py")
    archive = tmp_path / "evil.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("../escaped.txt", "boom")
    with pytest.raises(RuntimeError, match="unsafe path"):
        module.unpack(archive, tmp_path / "out")


def test_unpack_is_idempotent(tmp_path: Path) -> None:
    """A resumed run must not re-extract what is already there."""
    module = _load_script("download_luna16.py")
    archive = tmp_path / "ok.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("nested/a.txt", "hello")
    destination = tmp_path / "out"
    first = module.unpack(archive, destination)
    assert first == 1
    second = module.unpack(archive, destination)
    assert second == 0, "second unpack should see a populated folder and skip"
    assert (destination / "nested" / "a.txt").read_text() == "hello"


def test_download_resumes_and_rejects_a_bad_checksum(tmp_path: Path, monkeypatch) -> None:
    """A partial file resumes by byte range; a wrong checksum raises instead of passing."""
    module = _load_script("download_luna16.py")

    payload = b"A" * 64 + b"B" * 64
    asset = module.Asset("tiny.bin", 1, hashlib.md5(payload).hexdigest(), 0.0001)  # noqa: S324

    class FakeResponse:
        def __init__(self, body: bytes) -> None:
            self._body = body
            self.headers = {"Content-Length": str(len(body))}

        def read(self, n: int) -> bytes:
            chunk, self._body = self._body[:n], self._body[n:]
            return chunk

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    seen: dict = {}

    def fake_urlopen(request, timeout=0):  # noqa: ANN001, ARG001
        seen["range"] = request.headers.get("Range")
        offset = int(seen["range"].split("=")[1].rstrip("-")) if seen["range"] else 0
        return FakeResponse(payload[offset:])

    monkeypatch.setattr(module.urllib.request, "urlopen", fake_urlopen)

    target = tmp_path / "tiny.bin"
    partial = target.with_suffix(".bin.part")
    partial.write_bytes(payload[:64])

    out = module.download(asset, target, log=lambda *a, **k: None)
    assert seen["range"] == "bytes=64-", "a partial file must resume with a Range header"
    assert out.read_bytes() == payload

    # A checksum that does not match must fail loudly and leave nothing 'complete' behind.
    bad = module.Asset("bad.bin", 1, "0" * 32, 0.0001)
    monkeypatch.setattr(
        module.urllib.request, "urlopen", lambda request, timeout=0: FakeResponse(payload)
    )
    with pytest.raises(RuntimeError, match="md5"):
        module.download(bad, tmp_path / "bad.bin", log=lambda *a, **k: None)


def test_download_lidc_layout_is_pylidc_compatible() -> None:
    """JARVIS.md: the tree must start with the patient id so pylidc can find it."""
    module = _load_script("download_lidc.py")
    source = (SCRIPTS / "download_lidc.py").read_text(encoding="utf-8")
    # The template drives the on-disk layout; it must name PatientID first.
    assert "%PatientID" in source, "dirTemplate must start with the patient id"
    assert source.index("%PatientID") < source.index("%StudyInstanceUID")
    assert module.COLLECTION == "lidc_idri"


# ================================================================== manifest contract


def test_manifest_column_contract() -> None:
    """build_manifest promises exactly these columns; downstream steps rely on them."""
    from lungscope.data.manifest import MANIFEST_COLUMNS

    required = {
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
        "kernel",
        "has_xml",
        "xml_path",
        "readable",
        "error",
    }
    missing = required - set(MANIFEST_COLUMNS)
    assert not missing, f"manifest is missing {sorted(missing)}"


def test_build_manifest_on_an_empty_tree(tmp_path: Path) -> None:
    """An empty data dir yields an empty frame with the promised columns, not an exception."""
    pandas = pytest.importorskip("pandas")
    from lungscope.data.manifest import MANIFEST_COLUMNS, build_manifest

    frame = build_manifest(
        tmp_path,
        deep=False,
        luna_images=tmp_path / "none",
        lidc_root=tmp_path / "none",
        xml_root=tmp_path / "none",
    )
    assert isinstance(frame, pandas.DataFrame)
    assert list(frame.columns) == MANIFEST_COLUMNS
    assert len(frame) == 0


def test_match_luna_to_lidc_joins_on_series_uid() -> None:
    """A LUNA16 row takes the patient id of the LIDC row with the same series uid."""
    pandas = pytest.importorskip("pandas")
    from lungscope.data.manifest import match_luna_to_lidc

    frame = pandas.DataFrame(
        [
            {"dataset": "lidc_idri", "patient_id": "LIDC-IDRI-0001", "study_uid": "s1",
             "series_uid": "UID-A", "path": "/a", "format": "dicom", "is_lidc": True,
             "is_from_luna": False, "n_annotations": 0, "conclusion": ""},
            {"dataset": "luna16", "patient_id": "", "study_uid": "",
             "series_uid": "UID-A", "path": "/a.mhd", "format": "mhd", "is_lidc": False,
             "is_from_luna": True, "n_annotations": 0, "conclusion": ""},
            {"dataset": "luna16", "patient_id": "", "study_uid": "",
             "series_uid": "UID-MISSING", "path": "/b.mhd", "format": "mhd", "is_lidc": False,
             "is_from_luna": True, "n_annotations": 0, "conclusion": ""},
        ]
    )
    merged = match_luna_to_lidc(frame)

    luna = merged[merged["is_from_luna"]]
    assert (luna["patient_id"] == "LIDC-IDRI-0001").sum() == 1
    missing = merged[merged["series_uid"] == "UID-MISSING"].iloc[0]
    assert missing["patient_id"] == "", "an unmatched scan keeps an empty patient id"
    assert missing["conclusion"] == "no LIDC series with this uid"
    # The join must not invent rows.
    assert len(merged) == len(frame)


def test_unreadable_scan_becomes_a_row_not_an_exception(tmp_path: Path) -> None:
    """A scan that cannot be opened is recorded with readable=False and the error text."""
    from lungscope.data.manifest import Row, read_scan_into

    bogus = tmp_path / "broken.mhd"
    bogus.write_text("not a metaimage")
    row = Row(
        dataset="luna16",
        patient_id="",
        study_uid="",
        series_uid="BROKEN",
        path=str(bogus),
        format="mhd",
        is_from_luna=True,
    )
    filled = read_scan_into(row)
    assert filled.readable is False
    assert filled.error, "the error must be captured for Known issues"


# ==================================================== slice-position defect policy


def _written_dicom(folder: Path, z_positions: list[float], payloads: list[bytes]) -> None:
    """Write a tiny DICOM series with the given slice positions and pixel payloads.

    A real LIDC defect is a *position* problem, so the test has to control the positions
    directly. Each slice is a 2x2 int16 image whose pixels come from ``payloads``.
    """
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    import numpy as np

    folder.mkdir(parents=True, exist_ok=True)
    series_uid = generate_uid()
    study_uid = generate_uid()
    for index, (z, payload) in enumerate(zip(z_positions, payloads, strict=True)):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        dataset = Dataset()
        dataset.file_meta = meta
        dataset.SOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
        dataset.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
        dataset.StudyInstanceUID = study_uid
        dataset.SeriesInstanceUID = series_uid
        dataset.InstanceNumber = index + 1
        dataset.PatientID = "TEST"
        dataset.Rows = 2
        dataset.Columns = 2
        dataset.PixelSpacing = [0.5, 0.5]
        dataset.SliceThickness = 1.0
        dataset.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        dataset.ImagePositionPatient = [0.0, 0.0, float(z)]
        dataset.BitsAllocated = 16
        dataset.BitsStored = 16
        dataset.HighBit = 15
        dataset.PixelRepresentation = 1
        dataset.SamplesPerPixel = 1
        dataset.PhotometricInterpretation = "MONOCHROME2"
        dataset.RescaleSlope = 1.0
        dataset.RescaleIntercept = 0.0
        dataset.PixelData = np.asarray(payload, dtype=np.int16).reshape(2, 2).tobytes()
        dataset.save_as(folder / f"{index:03d}.dcm", enforce_file_format=True)


def _load(path: Path):
    from lungscope.io.load import load_scan

    return load_scan(path)


def test_identical_slices_at_one_position_are_dropped_losslessly(tmp_path: Path) -> None:
    """A plane copied twice is removed, and the volume is otherwise unchanged.

    The removed plane carries exactly the pixels the surviving plane carries, so nothing is
    interpolated or invented: the volume is the same volume.
    """
    import numpy as np

    planes = [np.full((2, 2), v, np.int16) for v in (10, 20, 30)]
    _written_dicom(tmp_path, [0.0, 1.0, 1.0, 2.0], [planes[0], planes[1], planes[1], planes[2]])

    scan = _load(tmp_path)
    assert scan.array.shape[0] == 3, "the duplicated plane must be removed"
    assert np.all(np.diff(scan.array.astype(int), axis=0) > 0)
    assert "duplicated" in scan.meta.get("repair", "")
    assert scan.spacing_xyz[2] == pytest.approx(1.0)


def test_different_slices_at_one_position_still_raise(tmp_path: Path) -> None:
    """Two *different* acquisitions at one position must not be silently merged.

    Nothing in the series says which position is wrong, so recovering either slice would be
    inventing geometry. The reader must refuse, and step 03 records the series instead.
    """
    import numpy as np

    from lungscope.errors import BadGeometry

    planes = [np.full((2, 2), v, np.int16) for v in (10, 20, 30)]
    other = np.full((2, 2), 999, np.int16)
    _written_dicom(tmp_path, [0.0, 1.0, 1.0, 2.0], [planes[0], planes[1], other, planes[2]])

    with pytest.raises(BadGeometry, match="duplicate"):
        _load(tmp_path)


def test_a_missing_slice_gap_is_never_padded(tmp_path: Path) -> None:
    """A gap in the slice sequence is reported, not filled with synthetic slices."""
    import numpy as np

    from lungscope.errors import BadGeometry

    planes = [np.full((2, 2), v, np.int16) for v in (10, 20, 30)]
    _written_dicom(tmp_path, [0.0, 1.0, 3.0], planes)

    with pytest.raises(BadGeometry, match="irregular"):
        _load(tmp_path)


# ============================================================ repository cleanliness


def test_git_does_not_track_anything_under_the_data_dirs() -> None:
    """`STEPS.md` step 03: "git status shows nothing from data/".

    Checked against git itself rather than by looking at the directory, because the point is
    that no downloaded byte can reach a commit. `runs/` and `storage/` are included for the
    same reason: `JARVIS.md` keeps all three out of the repository.
    """
    import subprocess

    tracked = subprocess.run(
        ["git", "ls-files"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    offenders = [
        path
        for path in tracked
        if path.split("/")[0] in {"data", "runs", "storage"}
    ]
    assert not offenders, f"git tracks files that must stay local: {offenders[:10]}"


def test_download_targets_are_gitignored() -> None:
    """The downloader's output folders are ignored, so a stray `git add -A` cannot add them."""
    import subprocess

    for path in ("data/raw/luna16/annotations.csv", "data/manifests/scans.parquet"):
        result = subprocess.run(
            ["git", "check-ignore", "-q", path],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, f"{path} is not gitignored"
