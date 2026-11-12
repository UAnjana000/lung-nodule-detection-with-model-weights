"""Step 05 gate: the splits are frozen, disjoint, and honest about the bundle.

These tests do not re-implement the splitter. They read `splits/*.csv` the way a training
script will -- through :func:`lungscope.data.splits.load_split` -- and check the properties
`STEPS.md` promises, against the manifest and the nodule table rather than against the code
that wrote the files.
"""

from __future__ import annotations

import ast
import csv
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SPLITS_DIR = REPO_ROOT / "splits"
SRC = REPO_ROOT / "src"

SPLIT_NAMES = ("train", "val", "test")
MIN_CLASS_NODULES = 5


# ---------------------------------------------------------------- helpers


def _settings():
    from lungscope.settings import get_settings

    return get_settings()


def _manifest():
    import pandas as pd

    path = _settings().manifests_dir / "scans.parquet"
    if not path.is_file():
        pytest.skip(f"{path} is not on this machine; the remote gate has it")
    frame = pd.read_parquet(path)
    return frame[frame["patient_id"].astype(str).str.strip() != ""]


def _nodules():
    import pandas as pd

    path = _settings().repo_root / "data" / "nodules.parquet"
    if not path.is_file():
        pytest.skip(f"{path} is not on this machine; the remote gate has it")
    return pd.read_parquet(path)


def _csv_rows(name: str) -> list[dict[str, str]]:
    path = SPLITS_DIR / f"{name}.csv"
    assert path.is_file(), f"{path} is missing; run `python -m lungscope.data.splits`"
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _bundle() -> set[str]:
    from lungscope.data.splits import read_bundle_series

    return read_bundle_series()


# ---------------------------------------------------------------- the files


@pytest.mark.parametrize("name", SPLIT_NAMES)
def test_every_split_file_exists_and_names_its_patients(name: str) -> None:
    rows = _csv_rows(name)
    assert rows, f"{name}.csv is empty"
    assert set(rows[0]) >= {"patient_id", "n_nodules"}, f"{name}.csv header is {list(rows[0])}"
    ids = [row["patient_id"] for row in rows]
    assert len(ids) == len(set(ids)), f"{name}.csv repeats a patient"


def test_test_csv_labels_each_patients_group() -> None:
    """`STEPS.md`: the test split is reported per group, so the group must be a column."""
    rows = _csv_rows("test")
    assert "group" in rows[0], "test.csv has no group column"
    groups = {row["group"] for row in rows}
    assert groups <= {"luna_fold0", "lidc_only"}, f"unexpected groups {groups}"
    assert groups == {"luna_fold0", "lidc_only"}, (
        f"the test split must cover both groups, it has {groups}"
    )


def test_the_group_column_agrees_with_the_manifest() -> None:
    """A patient is `luna_fold0` exactly when the manifest has a LUNA16 row for them."""
    manifest = _manifest()
    luna = set(manifest.loc[manifest["is_from_luna"].astype(bool), "patient_id"].astype(str))
    for row in _csv_rows("test"):
        expected = "luna_fold0" if row["patient_id"] in luna else "lidc_only"
        assert row["group"] == expected, (
            f"{row['patient_id']} is labelled {row['group']}, the manifest says {expected}"
        )


@pytest.mark.parametrize("name", SPLIT_NAMES)
def test_n_nodules_matches_the_nodule_table(name: str) -> None:
    """The column is a convenience for stratification, not a second source of truth."""
    counts = _nodules().groupby("patient_id").size().to_dict()
    for row in _csv_rows(name):
        expected = int(counts.get(row["patient_id"], 0))
        assert int(row["n_nodules"]) == expected, (
            f"{row['patient_id']} in {name}.csv says {row['n_nodules']}, table says {expected}"
        )


# ---------------------------------------------------------------- the rules


def _require_manifest() -> None:
    """Skip when this machine has no manifest, exactly as :func:`_manifest` does.

    ``assert_no_leakage`` raises ``FileNotFoundError`` rather than skipping, so the tests that
    call it need to check first; otherwise a workstation without the data mount reports a
    failure that says nothing about the splits.
    """
    from lungscope.data.splits import bundle_series_path, manifest_path

    for path in (manifest_path(), bundle_series_path()):
        if not Path(path).is_file():
            pytest.skip(f"{path} is not on this machine; the remote gate has it")


def test_no_patient_crosses_a_boundary() -> None:
    """The one rule that matters most: split by patient, never by nodule or series."""
    from lungscope.data.splits import assert_no_leakage

    _require_manifest()
    assert_no_leakage()


def test_every_patient_in_the_manifest_is_in_exactly_one_split() -> None:
    manifest = _manifest()
    expected = set(manifest["patient_id"].astype(str))
    seen: dict[str, str] = {}
    for name in SPLIT_NAMES:
        for row in _csv_rows(name):
            patient = row["patient_id"]
            assert patient not in seen, f"{patient} is in {seen[patient]} and {name}"
            seen[patient] = name
    assert set(seen) == expected, (
        f"{len(set(seen) - expected)} unknown and {len(expected - set(seen))} missing patients"
    )


def test_sizes_are_within_three_points_of_70_15_15() -> None:
    total = sum(len(_csv_rows(name)) for name in SPLIT_NAMES)
    shares = {name: 100.0 * len(_csv_rows(name)) / total for name in SPLIT_NAMES}
    wanted = {"train": 70.0, "val": 15.0, "test": 15.0}
    for name, share in shares.items():
        assert abs(share - wanted[name]) <= 3.0, (
            f"{name} is {share:.1f}% of patients, outside 15 +/- 3: {shares}"
        )


def test_no_test_patient_was_in_the_bundles_training_set() -> None:
    """The bundle saw part of LUNA16; a test patient it trained on is not a test patient."""
    # `_manifest()` skips when the data mount is absent, so resolve it before `_bundle()`,
    # which raises `FileNotFoundError` instead of skipping.
    manifest = _manifest()
    bundle = _bundle()
    by_patient = manifest.groupby(manifest["patient_id"].astype(str))["series_uid"].apply(
        lambda series: set(series.astype(str))
    )
    leaks = [
        row["patient_id"]
        for row in _csv_rows("test")
        if by_patient.get(row["patient_id"], set()) & bundle
    ]
    assert not leaks, f"{len(leaks)} test patients are in the bundle's training set: {leaks[:5]}"


@pytest.mark.parametrize("name", SPLIT_NAMES)
def test_every_split_has_five_nodules_of_each_class(name: str) -> None:
    """A split that cannot score a class is not a usable split."""
    table = _nodules()
    patients = {row["patient_id"] for row in _csv_rows(name)}
    subset = table[table["patient_id"].astype(str).isin(patients)]
    assert len(subset), f"{name} holds no nodules at all"

    for solidity in ("ggo", "part_solid", "solid"):
        count = int((subset["solidity"] == solidity).sum())
        assert count >= MIN_CLASS_NODULES, f"{name} has {count} {solidity} nodules"
    calcified = int((subset["calcification"] == True).sum())  # noqa: E712
    assert calcified >= MIN_CLASS_NODULES, f"{name} has {calcified} calcified nodules"


# ---------------------------------------------------------------- the guard rails


def test_load_split_refuses_test_without_the_flag() -> None:
    from lungscope.data.splits import load_split

    with pytest.raises(PermissionError):
        load_split("test")
    assert len(load_split("test", allow_test=True)) > 0


def test_load_split_rejects_an_unknown_name() -> None:
    from lungscope.data.splits import load_split

    with pytest.raises(ValueError):
        load_split("training")


def test_split_of_returns_the_single_home_of_a_patient() -> None:
    from lungscope.data.splits import SPLITS, split_of

    for name in SPLITS:
        rows = _csv_rows(name)
        # One patient per split is enough; checking all 1,010 three times is pointless.
        assert split_of(rows[0]["patient_id"]) == name
    with pytest.raises(KeyError):
        split_of("LIDC-IDRI-9999")


def test_no_source_file_opens_the_test_split_early() -> None:
    """`STEPS.md`: nothing before step 13 reads test. The flag may only appear in tests.

    Checked by parsing, not grepping, so a mention in a docstring does not count as a call.
    """
    offenders: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = node.func.id if isinstance(node.func, ast.Name) else None
            if name is None and isinstance(node.func, ast.Attribute):
                name = node.func.attr
            if name != "load_split":
                continue
            if any(kw.arg == "allow_test" for kw in node.keywords):
                offenders.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}")
    assert not offenders, (
        "src/ passes allow_test, which only the step 13 evaluation may do: " + str(offenders)
    )


def test_splits_are_the_only_place_patients_are_partitioned() -> None:
    """No other module may invent a split, or the frozen files stop being the truth."""
    offenders = []
    for path in sorted(SRC.rglob("*.py")):
        if path.name == "splits.py":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in {
                "make_splits",
                "train_test_split",
            }:
                offenders.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}")
    assert not offenders, f"a second splitter exists at {offenders}"


def test_the_split_csvs_are_committed() -> None:
    """They are public dataset IDs and the freeze only works if they are in the repo."""
    import subprocess

    for name in SPLIT_NAMES:
        relative = f"splits/{name}.csv"
        result = subprocess.run(  # noqa: S603 - fixed argv
            ["git", "check-ignore", "-q", "--no-index", relative],
            cwd=REPO_ROOT,
            capture_output=True,
        )
        assert result.returncode == 1, f"{relative} is gitignored, so it would not be frozen"
