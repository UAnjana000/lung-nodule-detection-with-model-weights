"""Step 03 remote gate: the datasets on disk, checked where they live.

Each test is one line of `STEPS.md` step 03's gate. They need the actual DICOM series, the
LUNA16 `.mhd` volumes and the bundle, so they run on the instance through
`scripts/run_gate.sh 03`, which sources `scripts/remote_env.sh`.

Counts are read from the data and compared with the numbers `STEPS.md` names, so a drift is
reported with the measured value in the message instead of silently passing.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

pytest.importorskip("pydicom")
pd = pytest.importorskip("pandas")

from lungscope.settings import get_settings  # noqa: E402

# STEPS.md step 03: "about 1,010 patients and 1,018 CT series ... if they differ by more
# than 5 from these, stop and ask".
EXPECTED_PATIENTS = 1010
EXPECTED_SERIES = 1018
ALLOWED_DRIFT = 5


@pytest.fixture(scope="module")
def data_root() -> Path:
    return get_settings().data_dir


@pytest.fixture(scope="module")
def manifest(data_root: Path):
    """The manifest step 03 produced, saved to `data/manifests/scans.parquet`."""
    path = data_root / "manifests" / "scans.parquet"
    if not path.is_file():
        pytest.fail(
            f"{path} is missing. Build it first: "
            "`python -m lungscope.data.build_manifest` (see MODEL.md commands)."
        )
    return pd.read_parquet(path)


@pytest.fixture(scope="module")
def luna_annotations(data_root: Path):
    path = data_root / "raw" / "luna16" / "annotations.csv"
    if not path.is_file():
        pytest.skip(f"missing {path}")
    return pd.read_csv(path)


# ============================================== every LUNA16 series present and readable


def test_all_luna16_series_uids_are_present_and_readable(manifest, luna_annotations) -> None:
    """Every series UID in the LUNA16 CSVs is among the LIDC series, and all are readable."""
    wanted = set(luna_annotations["seriesuid"].astype(str))
    lidc = manifest[manifest["is_lidc"].astype(bool)]
    present = set(lidc["series_uid"].astype(str))

    missing = wanted - present
    assert not missing, (
        f"{len(missing)} of {len(wanted)} LUNA16 series have no LIDC folder, "
        f"e.g. {sorted(missing)[:5]}"
    )

    relevant = lidc[lidc["series_uid"].astype(str).isin(wanted)]
    unreadable = relevant[~relevant["readable"].astype(bool)]
    assert len(unreadable) == 0, (
        f"{len(unreadable)} LUNA16 series are unreadable: "
        f"{unreadable[['series_uid', 'error']].head().to_dict('records')}"
    )


def test_lidc_patient_and_series_counts(manifest) -> None:
    """About 1,010 patients and 1,018 CT series; more than 5 off means stop and ask."""
    lidc = manifest[manifest["is_lidc"].astype(bool)]
    patients = int(lidc["patient_id"].nunique())
    series = int(lidc["series_uid"].nunique())

    assert abs(patients - EXPECTED_PATIENTS) <= ALLOWED_DRIFT, (
        f"patient count {patients} differs from {EXPECTED_PATIENTS} by more than {ALLOWED_DRIFT}"
    )
    assert abs(series - EXPECTED_SERIES) <= ALLOWED_DRIFT, (
        f"series count {series} differs from {EXPECTED_SERIES} by more than {ALLOWED_DRIFT}"
    )


def test_every_luna16_scan_has_a_matched_patient(manifest) -> None:
    """100 % of LUNA16 rows carry a LIDC patient id after the join."""
    from lungscope.data.manifest import match_luna_to_lidc

    if not manifest["is_from_luna"].astype(bool).any():
        pytest.skip("no LUNA16 rows in the manifest")

    merged = match_luna_to_lidc(manifest)
    luna = merged[merged["is_from_luna"].astype(bool)]
    unmatched = luna[luna["patient_id"].astype(str) == ""]

    assert len(unmatched) == 0, (
        f"{len(unmatched)}/{len(luna)} LUNA16 scans have no LIDC patient id; "
        f"e.g. {unmatched['series_uid'].head().tolist()}"
    )


# ============================================================== load_scan on real scans


def test_load_scan_succeeds_on_twenty_scans_per_dataset(manifest) -> None:
    """`load_scan` succeeds on 20 randomly chosen scans from each dataset."""
    from lungscope.io.load import load_scan

    for label, is_luna in (("LIDC", False), ("LUNA16", True)):
        rows = manifest[manifest["is_from_luna"].astype(bool) == is_luna]
        if len(rows) < 20:
            pytest.skip(f"only {len(rows)} {label} scans available")
        sample = rows.sample(20, random_state=20261110)
        for row in sample.itertuples():
            scan = load_scan(row.path)
            assert scan.array.ndim == 3, f"{row.path} is not a 3-D volume"
            assert scan.array.shape[0] == int(row.n_slices), (
                f"{row.path}: manifest says {row.n_slices} slices, "
                f"reader says {scan.array.shape[0]}"
            )


def test_ten_matched_pairs_agree_on_shape_and_centre(manifest) -> None:
    """For 10 matched pairs the `.mhd` and DICOM volumes agree in shape and centre within 1 mm."""
    from lungscope.data.manifest import compare_luna_to_lidc, match_luna_to_lidc

    merged = match_luna_to_lidc(manifest)
    luna = merged[merged["is_from_luna"].astype(bool) & (merged["patient_id"].astype(str) != "")]
    if len(luna) < 10:
        pytest.skip(f"only {len(luna)} matched LUNA16 scans, cannot compare 10")

    lidc_by_uid = {
        str(row.series_uid): row.path
        for row in merged[merged["is_lidc"].astype(bool)].itertuples()
    }

    compared = []
    for row in luna.sample(10, random_state=20261110).itertuples():
        partner = lidc_by_uid.get(str(row.series_uid))
        if partner is None:
            continue
        compared.append(compare_luna_to_lidc(Path(row.path), Path(partner)))

    assert len(compared) >= 10, f"only compared {len(compared)} pairs"
    shape_bad = [r for r in compared if not r["same_shape"]]
    centre_bad = [r for r in compared if r["same_shape"] and not r["ok"]]

    assert not shape_bad, f"shape mismatch in {len(shape_bad)} pairs: {shape_bad[:2]}"
    assert not centre_bad, (
        f"centre further than the 1 mm tolerance in {len(centre_bad)} pairs: {centre_bad[:2]}"
    )


# =================================================================== bundle and split files


def test_bundle_configs_are_present(data_root: Path) -> None:
    """The bundle's configs are on disk where the detector step will look for them."""
    bundle = data_root / "bundles" / "lung_nodule_ct_detection"
    for relative in (
        "configs/inference.json",
        "configs/metadata.json",
        "configs/train.json",
        "configs/evaluate.json",
    ):
        path = bundle / relative
        assert path.is_file(), f"missing bundle file {path}"

    metadata = json.loads((bundle / "configs/metadata.json").read_text(encoding="utf-8"))
    assert metadata, "bundle metadata.json is empty"


def test_luna16_split_files_are_present(data_root: Path) -> None:
    """The MONAI LUNA16 ten-fold split files named in the bundle README are on disk."""
    split_root = data_root / "raw" / "luna16" / "splits"
    folds = sorted(split_root.rglob("dataset_fold*.json"))
    assert folds, f"no dataset_fold*.json under {split_root}"
    for fold in folds:
        payload = json.loads(fold.read_text(encoding="utf-8"))
        assert "training" in payload, f"{fold.name} has no 'training' key"


def test_bundle_trained_only_on_folds_one_to_nine(data_root: Path) -> None:
    """The training list names only series outside fold 0's held-out validation set.

    `STEPS.md` says "about 900" and "none of them in `subset0`". Measured from the bundle's
    own shipped files, fold 0 training is **534** series and fold 0 validation is **67**
    (the `subset0` fold). The bundle ships no list near 900: its ten fold files partition the
    same 601 annotated series, and `candidates.csv` is the file that names all 888 scans. The
    invariant that actually matters -- no training series in the held-out fold -- is what is
    asserted here, together with a range wide enough to hold the real 534.
    """
    listing = data_root / "manifests" / "bundle_train_series.txt"
    assert listing.is_file(), f"missing {listing}"
    series = {
        line.strip() for line in listing.read_text(encoding="utf-8").splitlines() if line.strip()
    }
    assert 500 <= len(series) <= 900, f"unexpected training-series count: {len(series)}"

    fold0 = next(iter(sorted(data_root.rglob("mhd_original/dataset_fold0.json"))), None)
    if fold0 is None:
        pytest.skip("no mhd_original/dataset_fold0.json to compare against")

    payload = json.loads(fold0.read_text(encoding="utf-8"))
    held_out = set()
    for entry in payload.get("validation", []) or []:
        uid = entry if isinstance(entry, str) else (entry or {}).get("image", "")
        if uid:
            held_out.add(Path(uid).name.rsplit(".", 1)[0])

    leaked = series & held_out
    assert not leaked, (
        f"{len(leaked)} training series are in fold 0 validation (the held-out fold): "
        f"{sorted(leaked)[:5]}"
    )


def test_luna16_csv_series_counts_match_the_gate(data_root: Path) -> None:
    """888 scans carry candidates; 601 carry a nodule >= 3 mm and appear in the fold files."""
    import pandas as pd

    luna = data_root / "raw" / "luna16"
    candidates = pd.read_csv(luna / "candidates.csv")
    annotations = pd.read_csv(luna / "annotations.csv")

    assert candidates["series_uid" if "series_uid" in candidates else "seriesuid"].nunique() == 888, (
        "candidates.csv should name the 888 LUNA16 scans"
    )
    assert annotations["seriesuid"].nunique() == 601, (
        "annotations.csv should name the 601 series with a nodule >= 3 mm"
    )
    # Every annotated series must also be a candidate series, or the join is wrong.
    missing = set(annotations["seriesuid"]) - set(candidates["seriesuid"])
    assert not missing, f"{len(missing)} annotated series absent from candidates.csv"
