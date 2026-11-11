"""Step 05 gate (remote): the splits against the full manifest on the instance.

The local half already proves the files agree with `data/work/` copies. This half re-derives
the three things that only the instance can settle:

* the manifest it splits is the complete one (1,107 scans, every patient present), not a subset
  that happened to be on the workstation;
* `bundle_train_series.txt` on the instance is the list the exclusion was computed from;
* the frozen files on disk still pass `assert_no_leakage()` against *that* manifest.

Run on the instance: `python scripts/idle_guard.py gate 05`.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

SPLIT_NAMES = ("train", "val", "test")


@pytest.fixture(scope="module")
def settings():
    from lungscope.settings import get_settings

    return get_settings()


@pytest.fixture(scope="module")
def manifest(settings):
    import pandas as pd

    path = settings.manifests_dir / "scans.parquet"
    assert path.is_file(), f"{path} is missing; step 03 writes it"
    frame = pd.read_parquet(path)
    return frame[frame["patient_id"].astype(str).str.strip() != ""]


def _rows(settings, name: str) -> list[dict[str, str]]:
    path = settings.splits_dir / f"{name}.csv"
    assert path.is_file(), f"{path} is missing; commit the split files"
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_the_manifest_is_the_complete_one(manifest) -> None:
    """A split of half the cohort would pass every local check and be wrong."""
    assert len(manifest) >= 1_100, f"only {len(manifest)} scans in the manifest"
    assert manifest["patient_id"].astype(str).nunique() >= 1_000


def test_the_bundle_list_on_the_instance_has_the_series_it_claims(settings) -> None:
    from lungscope.data.splits import read_bundle_series

    bundle = read_bundle_series(settings.manifests_dir / "bundle_train_series.txt")
    assert len(bundle) == 534, f"bundle list holds {len(bundle)} series, step 03 recorded 534"
    assert all(len(uid) > 20 for uid in bundle), "a bundle entry does not look like a UID"


def test_the_split_covers_every_patient_on_the_instance(settings, manifest) -> None:
    expected = set(manifest["patient_id"].astype(str))
    seen: set[str] = set()
    for name in SPLIT_NAMES:
        seen |= {row["patient_id"] for row in _rows(settings, name)}
    missing = expected - seen
    extra = seen - expected
    assert not missing, f"{len(missing)} manifest patients are in no split: {sorted(missing)[:5]}"
    assert not extra, f"{len(extra)} split patients are not in the manifest: {sorted(extra)[:5]}"


def test_no_leakage_against_the_instance_manifest() -> None:
    from lungscope.data.splits import assert_no_leakage

    assert_no_leakage()


def test_test_patients_are_all_eligible(settings, manifest) -> None:
    """Every test patient must be absent from the bundle's training series, by construction."""
    from lungscope.data.splits import read_bundle_series

    bundle = read_bundle_series()
    by_patient = manifest.groupby(manifest["patient_id"].astype(str))["series_uid"].apply(
        lambda series: set(series.astype(str))
    )
    for row in _rows(settings, "test"):
        leaked = by_patient.get(row["patient_id"], set()) & bundle
        assert not leaked, f"{row['patient_id']} is a test patient the bundle trained on"


def test_the_test_groups_are_both_present_and_in_proportion(settings, manifest) -> None:
    """`ARCHITECTURE.md` §5.4 wants the two groups in proportion, and reported separately.

    "In proportion" is measured against the eligible pool, not against 50/50: only the 89
    LUNA16 fold-0 patients and the 388 LIDC-only patients are eligible in the first place, so
    a proportional test split is roughly 19% fold-0. The check is that the drawn share tracks
    the pool share; a 50/50 expectation would fail on correct output.
    """
    from lungscope.data.splits import read_bundle_series

    bundle = read_bundle_series()
    blocked = set(
        manifest.loc[manifest["series_uid"].astype(str).isin(bundle), "patient_id"].astype(str)
    )
    luna = set(manifest.loc[manifest["is_from_luna"].astype(bool), "patient_id"].astype(str))

    eligible = {
        patient
        for patient in manifest["patient_id"].astype(str)
        if patient not in blocked
    }
    pool = {
        "luna_fold0": len(eligible & luna),
        "lidc_only": len(eligible - luna),
    }

    rows = _rows(settings, "test")
    groups = {row["group"] for row in rows}
    assert groups == {"luna_fold0", "lidc_only"}, f"test groups are {groups}"

    for name, supply in pool.items():
        drawn = sum(1 for row in rows if row["group"] == name)
        assert drawn > 0, f"{name} is missing from the test split"
        wanted = 100.0 * supply / sum(pool.values())
        got = 100.0 * drawn / len(rows)
        assert abs(got - wanted) <= 5.0, (
            f"{name} is {got:.1f}% of test but {wanted:.1f}% of the eligible pool"
        )


def test_split_sizes_are_the_documented_ones(settings) -> None:
    """MODEL.md records the sizes; a silent reshuffle would leave the document lying."""
    sizes = {name: len(_rows(settings, name)) for name in SPLIT_NAMES}
    assert sizes == {"train": 706, "val": 152, "test": 152}, (
        f"split sizes are {sizes}, MODEL.md records 706/152/152"
    )
