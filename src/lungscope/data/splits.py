"""Frozen patient-level train/val/test splits.

The split is by **patient**, never by nodule or series: LIDC-IDRI ships several series per
patient and LUNA16 re-containers some of the same patients, so a series- or nodule-level split
would put the same person on both sides of the boundary and inflate every score.

Two constraints shape the code, both from `ARCHITECTURE.md` §5.4:

* **The pretrained detector bundle saw part of LUNA16 while it was trained.** A test patient
  must therefore not appear in `bundle_train_series.txt`. That leaves 477 of the 1,010 patients
  eligible for test, drawn from two groups: the 89 LUNA16 fold-0 patients, and the 388 LIDC
  patients that LUNA16 never released. The test split is filled from both in proportion.

* **The split files are committed and then frozen.** `splits/*.csv` holds public dataset IDs
  only. Once step 05 passes they are read-only, which is why the allocation is fully
  deterministic from `seed` rather than resampled until the counts look nice.

The test split is not read by any code before step 13, and :func:`load_split` enforces that by
refusing `"test"` unless the caller passes `allow_test`.
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

SPLITS = ("train", "val", "test")

#: `STEPS.md` step 05 asks for 70/15/15; the gate allows 3 percentage points of slack.
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
RATIO_TOLERANCE_POINTS = 3.0

#: The two eligible test groups, as labelled in `test.csv`.
GROUP_LUNA = "luna_fold0"
GROUP_ONLY = "lidc_only"

#: `STEPS.md`: every split must hold at least this many nodules of each class.
MIN_CLASS_NODULES = 5

SOLIDITY_CLASSES = ("ggo", "part_solid", "solid")

#: Nodule-count buckets used for stratification. Patients with 0 nodules are a bucket of their
#: own: they contribute detection negatives and would otherwise all land in train.
BUCKET_EDGES = [(0, 0), (1, 1), (2, 2), (3, 4), (5, 9), (10, 10**9)]


def _settings():
    from lungscope.settings import get_settings

    return get_settings()


def manifest_path() -> Path:
    return _settings().manifests_dir / "scans.parquet"


def bundle_series_path() -> Path:
    return _settings().manifests_dir / "bundle_train_series.txt"


def nodule_table_path() -> Path:
    """`build_nodules` writes this under the repo, not under the data mount."""
    return _settings().repo_root / "data" / "nodules.parquet"


def splits_dir() -> Path:
    return _settings().splits_dir


def read_bundle_series(path: Path | None = None) -> set[str]:
    """The series the pretrained bundle trained on. Comment lines and blanks are skipped."""
    path = Path(path or bundle_series_path())
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; step 03 writes it")
    series: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if text and not text.startswith("#"):
            series.add(text)
    return series


def _bucket(n_nodules: int) -> str:
    for low, high in BUCKET_EDGES:
        if low <= n_nodules <= high:
            return f"{low}" if low == high else f"{low}-{high if high < 10**9 else '+'}"
    return "10+"


def _apportion(counts: dict[str, int], total: int) -> dict[str, int]:
    """Largest-remainder apportionment of `total` over buckets, never exceeding supply."""
    pool = sum(counts.values())
    if total <= 0 or pool == 0:
        return dict.fromkeys(counts, 0)
    if total >= pool:
        return dict(counts)

    exact = {key: value * total / pool for key, value in counts.items()}
    share = {key: min(int(value), counts[key]) for key, value in exact.items()}
    left = total - sum(share.values())
    # Whole patients: hand the leftovers to the largest fractional parts, ties by bucket name
    # so the result does not depend on dict ordering.
    order = sorted(counts, key=lambda key: (-(exact[key] - int(exact[key])), key))
    for key in order:
        if left <= 0:
            break
        if share[key] < counts[key]:
            share[key] += 1
            left -= 1
    return share


def load_patient_table(
    manifest: Path | None = None, nodules: Path | None = None
) -> tuple[dict[str, str], dict[str, int], set[str]]:
    """Return `(patient -> group, patient -> n_nodules, bundle series)`.

    Every patient in the manifest gets a group: :data:`GROUP_LUNA` when any of their series came
    from LUNA16, :data:`GROUP_ONLY` otherwise. A patient that appears in both datasets is one
    patient (the manifest already joined them on `series_uid`).
    """
    import pandas as pd

    manifest = Path(manifest or manifest_path())
    nodules = Path(nodules or nodule_table_path())
    for path in (manifest, nodules):
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing; earlier steps write it")

    scans = pd.read_parquet(manifest)
    table = pd.read_parquet(nodules)

    scans = scans[scans["patient_id"].astype(str).str.strip() != ""]
    luna_patients = set(scans.loc[scans["is_from_luna"].astype(bool), "patient_id"].astype(str))

    patients = sorted(set(scans["patient_id"].astype(str)))
    groups = {p: (GROUP_LUNA if p in luna_patients else GROUP_ONLY) for p in patients}

    counts = {p: 0 for p in patients}
    for patient, n in table.groupby("patient_id").size().items():
        if str(patient) in counts:
            counts[str(patient)] = int(n)

    return groups, counts, read_bundle_series()


def _blocked_patients(bundle: set[str]) -> set[str]:
    """Patients whose series the bundle trained on, resolved through the manifest."""
    import pandas as pd

    scans = pd.read_parquet(manifest_path())
    scans = scans[scans["patient_id"].astype(str).str.strip() != ""]
    hits = scans.loc[scans["series_uid"].astype(str).isin(bundle), "patient_id"].astype(str)
    return set(hits)


def _draw(
    pool: list[str], counts: dict[str, int], total: int, rng: random.Random
) -> list[str]:
    """Take `total` patients from `pool`, stratified by nodule-count bucket."""
    by_bucket: dict[str, list[str]] = {}
    for patient in pool:
        by_bucket.setdefault(_bucket(counts[patient]), []).append(patient)
    for key in by_bucket:
        # Sorted first, then shuffled with the seeded generator: `random.shuffle` alone would
        # depend on the incoming order, which comes from a set elsewhere.
        by_bucket[key] = sorted(by_bucket[key])
        rng.shuffle(by_bucket[key])

    supply = {key: len(value) for key, value in by_bucket.items()}
    want = _apportion(supply, total)

    chosen: list[str] = []
    for key in sorted(by_bucket):
        chosen.extend(by_bucket[key][: want[key]])
    return chosen


def _class_counts(patients, nodules) -> dict[str, int]:
    """Nodules per solidity class plus `calcified`, over a patient set."""
    subset = nodules[nodules["patient_id"].astype(str).isin({str(p) for p in patients})]

    result = dict.fromkeys(SOLIDITY_CLASSES, 0)
    result["calcified"] = 0
    if not len(subset):
        return result
    for name, n in subset["solidity"].value_counts().items():
        if isinstance(name, str) and name in result:
            result[name] = int(n)
    result["calcified"] = int((subset["calcification"] == True).sum())  # noqa: E712
    return result


def make_splits(seed: int = 17) -> None:
    """Write `splits/train.csv`, `val.csv` and `test.csv`.

    Deterministic: the same `seed` and the same inputs always produce byte-identical files.
    Raises rather than writing a split that violates the leakage rule or the class floors.
    """
    import pandas as pd

    groups, counts, bundle = load_patient_table()
    blocked = _blocked_patients(bundle)

    all_patients = sorted(groups)
    n_total = len(all_patients)
    if n_total == 0:
        raise RuntimeError("the manifest names no patients")

    eligible = [p for p in all_patients if p not in blocked]
    if not eligible:
        raise RuntimeError(
            "every patient is in the bundle's training set; the test split would be empty"
        )

    targets = {split: round(RATIOS[split] * n_total) for split in SPLITS}
    targets["train"] = n_total - targets["val"] - targets["test"]

    rng = random.Random(seed)

    # ---- test: eligible only, both groups, in proportion ----------------------
    fold0 = [p for p in eligible if groups[p] == GROUP_LUNA]
    only = [p for p in eligible if groups[p] == GROUP_ONLY]
    group_targets = _apportion({GROUP_LUNA: len(fold0), GROUP_ONLY: len(only)}, targets["test"])
    if group_targets[GROUP_LUNA] == 0 or group_targets[GROUP_ONLY] == 0:
        raise RuntimeError(
            f"the test split cannot cover both groups: {group_targets} from "
            f"{len(fold0)} fold-0 and {len(only)} LIDC-only patients"
        )

    test = _draw(fold0, counts, group_targets[GROUP_LUNA], rng)
    test += _draw(only, counts, group_targets[GROUP_ONLY], rng)

    # ---- train and val: everyone else, including the blocked patients ---------
    rest = [p for p in all_patients if p not in set(test)]
    val = _draw(rest, counts, targets["val"], rng)
    rest_set = set(val)
    train = [p for p in rest if p not in rest_set]

    allocated = {"train": train, "val": val, "test": test}

    # ---- the promises the gate checks, before anything is written -------------
    _check_sizes(allocated, n_total)
    _check_disjoint(allocated)
    _check_no_bundle_leakage(allocated, bundle, groups, counts)
    _check_floors(allocated)

    out = splits_dir()
    out.mkdir(parents=True, exist_ok=True)
    table = pd.read_parquet(nodule_table_path())
    class_counts = {s: _class_counts(allocated[s], table) for s in SPLITS}

    for split in SPLITS:
        rows = sorted(allocated[split])
        path = out / f"{split}.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            header = ["patient_id", "n_nodules"] + (["group"] if split == "test" else [])
            writer.writerow(header)
            for patient in rows:
                row = [patient, counts[patient]]
                if split == "test":
                    row.append(groups[patient])
                writer.writerow(row)

    print(f"splits written to {out}")
    for split in SPLITS:
        share = 100.0 * len(allocated[split]) / n_total
        classes = " ".join(f"{name}={n}" for name, n in class_counts[split].items())
        print(f"  {split:<5} {len(allocated[split]):>4} patients {share:5.1f}%   {classes}")
    print(f"  {len(blocked)} patients excluded from test (in the bundle's training set)")


def _check_sizes(allocated: dict[str, list[str]], n_total: int) -> None:
    for split in SPLITS:
        points = 100.0 * len(allocated[split]) / n_total
        if abs(points - 100.0 * RATIOS[split]) > RATIO_TOLERANCE_POINTS:
            raise RuntimeError(
                f"{split} is {points:.1f}% of patients, outside "
                f"{100.0 * RATIOS[split]:.0f} +/- {RATIO_TOLERANCE_POINTS:.0f}"
            )


def _check_disjoint(allocated: dict[str, list[str]]) -> None:
    seen: dict[str, str] = {}
    for split in SPLITS:
        for patient in allocated[split]:
            if patient in seen:
                raise RuntimeError(f"{patient} is in both {seen[patient]} and {split}")
            seen[patient] = split


def _check_no_bundle_leakage(allocated, bundle, groups, counts) -> None:
    import pandas as pd

    scans = pd.read_parquet(manifest_path())
    scans = scans[scans["patient_id"].astype(str).str.strip() != ""]
    for patient in allocated["test"]:
        rows = scans[scans["patient_id"].astype(str) == patient]
        leaked = set(rows["series_uid"].astype(str)) & bundle
        if leaked:
            raise RuntimeError(
                f"test patient {patient} has {len(leaked)} series in the bundle's training set"
            )


def _check_floors(allocated) -> None:
    import pandas as pd

    table = pd.read_parquet(nodule_table_path())
    for split in SPLITS:
        counts = _class_counts(allocated[split], table)
        short = {name: n for name, n in counts.items() if n < MIN_CLASS_NODULES}
        if short:
            raise RuntimeError(
                f"{split} has too few nodules in {short}; the gate needs "
                f"{MIN_CLASS_NODULES} of each"
            )


def _read_split(name: str) -> pd.DataFrame:
    import pandas as pd

    if name not in SPLITS:
        raise ValueError(f"unknown split {name!r}; expected one of {SPLITS}")
    path = splits_dir() / f"{name}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; run `python -m lungscope.data.splits`")
    return pd.read_csv(path)


def load_split(name: str, allow_test: bool = False):
    """The patients in `name`, as a DataFrame.

    `"test"` raises unless the caller passes `allow_test`. Nothing before step 13 may read it:
    a threshold tuned on test is no longer a test. Only the final evaluation activates it.
    """
    if name == "test" and not allow_test:
        raise PermissionError(
            "the test split is off limits until step 13; pass allow_test only from the "
            "final evaluation"
        )
    return _read_split(name)


def split_of(patient_id: str) -> str:
    """Which split a patient belongs to. Raises if the patient is in none or several."""
    patient = str(patient_id)
    found: list[str] = []
    for name in SPLITS:
        frame = _read_split(name)
        if patient in set(frame["patient_id"].astype(str)):
            found.append(name)
    if not found:
        raise KeyError(f"{patient} is in no split")
    if len(found) > 1:
        raise RuntimeError(f"{patient} is in {found}")
    return found[0]


def assert_no_leakage() -> None:
    """Raise if any patient crosses a boundary, or any test patient is bundle-trained."""
    frames = {name: _read_split(name) for name in SPLITS}
    members: dict[str, list[str]] = {}
    for name, frame in frames.items():
        for patient in frame["patient_id"].astype(str):
            members.setdefault(patient, []).append(name)

    crossing = {p: names for p, names in members.items() if len(names) > 1}
    if crossing:
        sample = dict(list(crossing.items())[:5])
        raise AssertionError(f"{len(crossing)} patients cross a split boundary: {sample}")

    bundle = read_bundle_series()
    import pandas as pd

    scans = pd.read_parquet(manifest_path())
    scans = scans[scans["patient_id"].astype(str).str.strip() != ""]
    by_patient = scans.groupby(scans["patient_id"].astype(str))["series_uid"].apply(
        lambda series: set(series.astype(str))
    )
    leaks = [
        patient
        for patient in frames["test"]["patient_id"].astype(str)
        if by_patient.get(patient, set()) & bundle
    ]
    if leaks:
        raise AssertionError(
            f"{len(leaks)} test patients have series in the bundle's training set: {leaks[:5]}"
        )

    covered = len(members)
    expected = int(scans["patient_id"].astype(str).nunique())
    if covered != expected:
        raise AssertionError(f"{covered} patients are split out, the manifest names {expected}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--check", action="store_true", help="verify the split files only")
    args = parser.parse_args(argv)

    if args.check:
        assert_no_leakage()
        print("no leakage")
        return 0

    make_splits(seed=args.seed)
    assert_no_leakage()
    print("no leakage")
    return 0


if __name__ == "__main__":
    sys.exit(main())
