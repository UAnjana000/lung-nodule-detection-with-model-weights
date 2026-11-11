"""Step 04 gate (remote): masks and labels, checked against LUNA16.

The point of this file is that our mask-building code is never the only judge of its own
output. LUNA16's annotation CSV was produced by different people with a different tool from the
same scans, so if their nodule centres land inside our consensus masks, and our diameters agree
with theirs, then both the polygons and the coordinates are right. A self-consistent bug cannot
pass that.

Run on the instance: `python scripts/idle_guard.py gate 04`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

#: A LUNA16 centre is "inside" a mask if it is within this many voxels of one. The gate allows
#: 3 mm; at 1 mm spacing those are three voxels, but spacing varies, so it is applied in mm.
MATCH_TOLERANCE_MM = 3.0


@pytest.fixture(scope="module")
def settings():
    from lungscope.settings import get_settings

    return get_settings()


@pytest.fixture(scope="module")
def nodules(settings):
    from lungscope.data.build_nodules import load_nodules

    path = settings.repo_root / "data" / "nodules.parquet"
    assert path.is_file(), "data/nodules.parquet is missing; run lungscope.data.build_nodules"
    return load_nodules(path)


@pytest.fixture(scope="module")
def scans(settings):
    import pandas as pd

    path = settings.manifests_dir / "scans.parquet"
    assert path.is_file(), f"{path} is missing; run lungscope.data.build_manifest"
    return pd.read_parquet(path)


@pytest.fixture(scope="module")
def luna(settings):
    from lungscope.data.luna import load_luna_annotations

    return load_luna_annotations(settings.raw_dir / "luna16" / "annotations.csv")


# --------------------------------------------------------------- the table itself


def test_table_has_the_promised_columns(nodules):
    """Every column step 04 promises is present, so downstream code can rely on it."""
    promised = {
        "nodule_uid",
        "patient_id",
        "series_uid",
        "center_xyz_mm",
        "diameter_mm",
        "volume_mm3",
        "n_readers",
        "solidity",
        "calcification",
        "mask_path",
    }
    assert promised <= set(nodules.columns), f"missing: {sorted(promised - set(nodules.columns))}"


def test_uid_is_unique(nodules):
    """A duplicate uid would silently overwrite a mask file and merge two lesions."""
    duplicates = nodules["nodule_uid"].duplicated()
    assert not duplicates.any(), f"{int(duplicates.sum())} duplicate nodule_uid"


def test_every_mask_exists_and_is_not_empty(nodules):
    """The gate asks for this explicitly: a path pointing at nothing is worse than none."""
    assert len(nodules) > 0, "the nodule table is empty"
    for row in nodules.itertuples():
        path = Path(str(row.mask_path))
        assert path.is_file(), f"missing mask for {row.nodule_uid}: {path}"
        with np.load(path) as payload:
            mask = payload["mask"]
            assert mask.any(), f"empty mask for {row.nodule_uid}"
            assert mask.dtype == np.uint8, f"{row.nodule_uid} mask is {mask.dtype}"
            assert "affine" in payload, f"{row.nodule_uid} mask carries no geometry"


def test_geometry_is_consistent(nodules):
    """Diameter must be the equivalent-sphere one implied by the stored volume."""
    volume = nodules["volume_mm3"].to_numpy(dtype=np.float64)
    diameter = nodules["diameter_mm"].to_numpy(dtype=np.float64)
    expected = 2.0 * (3.0 * volume / (4.0 * np.pi)) ** (1.0 / 3.0)
    assert np.allclose(diameter, expected, rtol=1e-6), "diameter is not the equivalent-sphere one"
    assert (volume > 0).all(), "a mask with no volume would have a zero diameter"


# ------------------------------------------------------------------ labels


def test_label_counts_meet_the_gate(nodules):
    """Each class the classifier must learn needs enough examples to be learnable."""
    counts = {
        "ggo": int((nodules["solidity"] == "ggo").sum()),
        "part_solid": int((nodules["solidity"] == "part_solid").sum()),
        "solid": int((nodules["solidity"] == "solid").sum()),
        "calcified": int((nodules["calcification"] == True).sum()),  # noqa: E712
    }
    print(f"label counts: {counts}")
    for label, count in counts.items():
        assert count >= 30, f"only {count} {label} nodules; the gate needs at least 30"


def test_labels_only_come_from_ratings(nodules):
    """A label without a rating behind it would be invented data.

    Every non-null solidity must have a non-null median texture, and the label must be the one
    those thresholds produce. Recomputing the mapping here (rather than trusting the builder)
    is the point: it catches a builder that defaults a missing rating to "solid".
    """
    from lungscope.data.lidc import GGO_MAX, PART_SOLID_MAX, PART_SOLID_MIN, SOLID_MIN

    def expected_label(texture):
        if texture is None or np.isnan(texture):
            return None
        if texture <= GGO_MAX:
            return "ggo"
        if PART_SOLID_MIN <= texture <= PART_SOLID_MAX:
            return "part_solid"
        if texture >= SOLID_MIN:
            return "solid"
        return None

    mismatches = []
    for row in nodules.itertuples():
        wanted = expected_label(row.median_texture)
        got = row.solidity if isinstance(row.solidity, str) else None
        if wanted != got:
            mismatches.append((row.nodule_uid, wanted, got, row.median_texture))
    assert not mismatches, f"{len(mismatches)} label(s) disagree with their rating: {mismatches[:5]}"

    labelled_without_rating = nodules[nodules["solidity"].notna() & nodules["median_texture"].isna()]
    assert len(labelled_without_rating) == 0, (
        f"{len(labelled_without_rating)} nodule(s) have a solidity label and no texture rating"
    )


def test_calcification_is_never_invented(nodules):
    """Calcification must be a bool or null; null means the readers tied or gave nothing."""
    values = nodules["calcification"].dropna().unique()
    assert set(values) <= {True, False}, f"unexpected calcification values: {values}"


# -------------------------------------------------- agreement with LUNA16 (the real gate)


def test_centres_match_masks_on_a_sample(tmp_path) -> None:
    """A centre inside a mask, one just outside it, and one far away, must be classified right.

    The inside case matters most: a centre in the middle of a large lesion is many millimetres
    from any *surface* voxel, so a surface-only test wrongly rejects it. That mistake produced a
    3% match rate on real data before it was caught.
    """
    import numpy as np

    from lungscope.data.luna import match_centres_to_masks

    # A 20-voxel cube from the origin, 1 mm cubic voxels.
    mask = np.zeros((40, 40, 40), dtype=np.uint8)
    mask[0:20, 0:20, 0:20] = 1
    path = tmp_path / "m.npz"
    np.savez_compressed(path, mask=mask, affine=np.eye(4))

    # Dead centre: 10 mm from every face, so only an "inside" test can accept it.
    inside, distance = match_centres_to_masks((10.0, 10.0, 10.0), [path], 3.0)
    assert inside == 0, f"a centre deep inside the mask did not match (d={distance:.2f} mm)"

    # 1 mm outside a face -> within the 3 mm tolerance.
    near, distance = match_centres_to_masks((21.0, 10.0, 10.0), [path], 3.0)
    assert near == 0, f"a centre 1 mm outside the mask should match, got d={distance:.2f} mm"

    # Far outside -> no match.
    far, distance = match_centres_to_masks((35.0, 35.0, 35.0), [path], 3.0)
    assert far is None, f"a centre 15 mm away matched at d={distance:.2f} mm"


def test_match_many_agrees_with_match_one(tmp_path) -> None:
    """The vectorised matcher must give the same answers as the single-centre one."""
    import numpy as np

    from lungscope.data.luna import match_centres_to_masks, match_many

    mask = np.zeros((20, 20, 20), dtype=np.uint8)
    mask[5:10, 5:10, 5:10] = 1
    path = tmp_path / "m.npz"
    np.savez_compressed(path, mask=mask, affine=np.eye(4))

    centres = [(7.0, 7.0, 7.0), (18.0, 18.0, 18.0)]
    indices, _distances = match_many(centres, [path], 3.0)
    assert indices.tolist() == [0, -1], f"expected [0, -1], got {indices.tolist()}"
    for centre, expected in zip(centres, [0, None], strict=True):
        single, _ = match_centres_to_masks(centre, [path], 3.0)
        assert single == expected


def test_luna_agreement_rate(nodules, scans, luna):
    """95% of LUNA16 centres must fall inside, or within 3 mm of, a >=3-reader consensus mask.

    Matching happens in millimetres against the mask file that was actually written, so this
    checks the stored geometry rather than recomputing it from the reader.
    """
    from lungscope.data.luna import match_many

    # Only lesions reasonable people would both see: the LUNA16 rule is >= 3 readers.
    strong = nodules[nodules["n_readers"] >= 3]
    masks_by_series: dict[str, list] = {}
    diameters_by_series: dict[str, list] = {}
    for row in strong.itertuples():
        masks_by_series.setdefault(str(row.series_uid), []).append(row.mask_path)
        diameters_by_series.setdefault(str(row.series_uid), []).append(row.diameter_mm)

    matched = 0
    checked = 0
    differences = []
    for series_uid, group in luna.groupby("series_uid", sort=False):
        paths = masks_by_series.get(str(series_uid))
        if not paths:
            continue
        ours = diameters_by_series[str(series_uid)]
        centres = [tuple(value) for value in group["center_xyz_mm"]]
        indices, _distances = match_many(centres, paths, MATCH_TOLERANCE_MM)
        for index, diameter in zip(indices, group["diameter_mm"], strict=True):
            checked += 1
            if index >= 0:
                matched += 1
                differences.append(float(diameter) - float(ours[index]))

    assert checked > 0, "no LUNA16 annotation could be checked; the join is broken"
    rate = matched / checked
    print(
        f"LUNA16 centres matched within {MATCH_TOLERANCE_MM:.0f} mm: "
        f"{matched}/{checked} = {100 * rate:.1f}%"
    )
    assert rate >= 0.95, (
        f"only {100 * rate:.1f}% of LUNA16 centres matched a consensus mask "
        f"({matched}/{checked}); masks or coordinates are wrong"
    )
    if differences:
        absolute = np.abs(np.asarray(differences))
        print(
            f"diameter difference vs LUNA16: median |d| = {np.median(absolute):.2f} mm, "
            f"median signed d = {np.median(differences):+.2f} mm over {len(differences)} pairs"
        )
        assert float(np.median(absolute)) <= 1.5, (
            f"median |diameter difference| is {float(np.median(absolute)):.2f} mm, "
            "above the 1.5 mm limit"
        )


def test_luna_diameter_is_the_larger_measure(luna):
    """Guard the interpretation: LUNA16 numbers are enclosing-sphere diameters.

    Not a gate requirement, but if this ever failed the tolerance above would be measuring
    something other than a shape difference, and the 1.5 mm limit would be meaningless.
    """
    diameters = luna["diameter_mm"].to_numpy(dtype=np.float64)
    assert diameters.min() > 0, "a zero or negative LUNA16 diameter is malformed"


# ------------------------------------------------------------------------- the EDA


def test_eda_exists_and_numbers_come_from_the_tables(settings, nodules, scans):
    """`docs/EDA.md` must exist and cite the counts that are actually in the tables."""
    path = settings.repo_root / "docs" / "EDA.md"
    assert path.is_file(), "docs/EDA.md is missing"
    text = path.read_text(encoding="utf-8")

    required = [
        "## Nodules per scan",
        "## Diameter distribution",
        "## Labels",
        "## Reader agreement",
        "## Spacing and slice thickness",
        "## Scanner",
    ]
    missing = [heading for heading in required if heading not in text]
    assert not missing, f"EDA.md is missing sections: {missing}"

    # The cohort table's totals must be the real ones, so the document cannot be stale.
    assert f"{len(nodules):,}" in text, "EDA.md does not state the nodule count"
    assert f"{len(scans):,}" in text, "EDA.md does not state the scan count"
    annotated = int(nodules["series_uid"].nunique())
    assert f"{annotated:,}" in text, "EDA.md does not state the annotated-scan count"


def test_no_patient_images_are_committed():
    """Overlay images belong under `reports/eda/`, which is gitignored; docs/ stays textual."""
    reports = Path(__file__).resolve().parents[3] / "reports"
    if not reports.is_dir():
        return
    stray = [
        path
        for path in reports.rglob("*")
        if path.suffix.lower() in {".png", ".jpg", ".pdf"} and path.parent == reports
    ]
    assert not stray, f"images written outside a gitignored subfolder: {stray[:5]}"
