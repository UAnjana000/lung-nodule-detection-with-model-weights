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
