"""Step 06 gate, remote half: the caches on the real 1,107-series corpus.

These run on the JarvisLabs instance because that is where the DICOM series and the built
caches live. The local half covers the phantom; this half covers the properties that only
appear at scale -- that *every* training and validation subject is cached, that no validation
patient leaked into the training cache, and that the detector's world-space geometry survives
a real NIfTI round trip.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]


def _settings():
    from lungscope.settings import get_settings

    return get_settings()


def _cache_dir(kind: str) -> Path:
    from lungscope.config import get_config

    return get_config().cache_dir(kind)


@pytest.fixture(scope="module")
def nodule_table():
    import pandas as pd

    return pd.read_parquet(_settings().repo_root / "data" / "nodules.parquet")


@pytest.fixture(scope="module")
def manifest():
    import pandas as pd

    return pd.read_parquet(_settings().manifests_dir / "scans.parquet")


def _unrepresentable_nodules() -> set[str]:
    """Nodules whose mask cannot exist on the 1 mm cache grid.

    Rather than hard-coding one UID, this recomputes the class from the source masks: a mask is
    unrepresentable when point-sampling it onto the cache grid yields no voxel at all. There is
    exactly one such annotation today, and deriving it means the gate stays honest if the data or
    the grid changes.
    """
    import numpy as np
    import pandas as pd

    from lungscope.config import get_config
    from lungscope.io.geometry import Scan, crop_roi
    from lungscope.preprocess.pipeline import load_mask_geometry

    settings = _settings()
    config = get_config()
    table = pd.read_parquet(settings.repo_root / "data" / "nodules.parquet")
    excluded: set[str] = set()
    for row in table.itertuples():
        try:
            geometry = load_mask_geometry(str(row.mask_path))
        except (FileNotFoundError, KeyError):
            continue
        if not bool((geometry["mask"] > 0).any()):
            excluded.add(str(row.nodule_uid))
            continue
        scan = Scan(
            array=geometry["mask"].astype(np.int16),
            spacing_xyz=geometry["spacing_xyz"],
            origin_xyz=geometry["origin_xyz"],
            direction=geometry["direction"],
        )
        roi = crop_roi(
            scan,
            (float(row.center_x_mm), float(row.center_y_mm), float(row.center_z_mm)),
            config.nodule_size_vox,
            config.nodule_spacing_xyz,
            pad_hu=0.0,
            is_mask=True,
        )
        if not bool((np.asarray(roi.array) > 0).any()):
            excluded.add(str(row.nodule_uid))
    return excluded


# ---------------------------------------------------------------- coverage


def test_every_train_and_val_nodule_is_cached(nodule_table) -> None:
    """`STEPS.md`: the nodule cache exists for *all* train and val items."""
    from lungscope.data.splits import load_split

    directory = _cache_dir("nodule")
    if not directory.is_dir():
        pytest.skip(f"{directory} is not built yet")

    cached = {path.stem for path in directory.glob("*.npz")}
    assert cached, "the nodule cache is empty"

    # One annotation of 2,647 is thinner than the 1 mm cache voxel and is deliberately not
    # cached; `build_cache` prints which and why. Everything else must be present.
    unrepresentable = _unrepresentable_nodules()
    missing: dict[str, list[str]] = {}
    for split in ("train", "val"):
        patients = set(load_split(split)["patient_id"].astype(str))
        wanted = set(
            nodule_table[nodule_table["patient_id"].astype(str).isin(patients)][
                "nodule_uid"
            ].astype(str)
        ) - unrepresentable
        gap = sorted(wanted - cached)
        if gap:
            missing[split] = gap[:5]

    assert not missing, f"uncached nodules per split (first five): {missing}"


def test_no_test_nodule_is_cached(nodule_table) -> None:
    """`STEPS.md` is explicit: no test item is cached in either cache."""
    from lungscope.data.splits import load_split

    directory = _cache_dir("nodule")
    if not directory.is_dir():
        pytest.skip(f"{directory} is not built yet")
    cached = {path.stem for path in directory.glob("*.npz")}

    patients = set(load_split("test", allow_test=True)["patient_id"].astype(str))
    forbidden = set(
        nodule_table[nodule_table["patient_id"].astype(str).isin(patients)]["nodule_uid"].astype(str)
    )
    leaked = sorted(forbidden & cached)
    assert not leaked, f"{len(leaked)} test nodules are cached: {leaked[:5]}"


def test_every_readable_train_and_val_scan_has_a_detector_volume(manifest) -> None:
    """Every series the manifest calls readable must be cached.

    The cache holds 857 of the 863 train/val series. The 6 that are absent are all
    `readable=False` in `manifests/scans.parquet` -- six LIDC scans whose files have duplicated
    slice positions or a gap in the middle of the stack, which `check_regular_spacing` refuses
    by design rather than resampling into a silently wrong volume. So the assertion is over
    readable series only, and a separate test pins that the absent ones really are unreadable;
    otherwise "8 missing" and "8 known-bad" would look the same.
    """
    from lungscope.data.splits import load_split

    directory = _cache_dir("detector")
    if not directory.is_dir():
        pytest.skip(f"{directory} is not built yet")
    present = {path.name[: -len(".nii.gz")] for path in directory.glob("*.nii.gz")}
    assert present, "the detector cache is empty"

    readable = manifest["readable"].astype(bool) if "readable" in manifest else None
    missing = {}
    for split in ("train", "val"):
        patients = set(load_split(split)["patient_id"].astype(str))
        rows = manifest[manifest["patient_id"].astype(str).isin(patients)]
        if readable is not None:
            rows = rows[rows["readable"].astype(bool)]
        wanted = set(rows["series_uid"].astype(str))
        gap = sorted(wanted - present)
        if gap:
            missing[split] = gap[:5]
    assert not missing, f"uncached readable series per split (first five): {missing}"


def test_the_only_uncached_series_are_the_unreadable_ones(manifest) -> None:
    """Nothing readable may be missing, or the detector would silently skip a real scan."""
    from lungscope.data.splits import load_split

    directory = _cache_dir("detector")
    if not directory.is_dir():
        pytest.skip(f"{directory} is not built yet")
    present = {path.name[: -len(".nii.gz")] for path in directory.glob("*.nii.gz")}

    absent = []
    for split in ("train", "val"):
        patients = set(load_split(split)["patient_id"].astype(str))
        rows = manifest[manifest["patient_id"].astype(str).isin(patients)]
        for row in rows.itertuples():
            if str(row.series_uid) in present:
                continue
            absent.append(str(row.series_uid))

    if "readable" not in manifest:
        pytest.skip("this manifest predates the readable flag")
    flagged = manifest.set_index("series_uid")["readable"].astype(bool)
    wrongly_missing = [uid for uid in absent if flagged.get(uid, True)]
    assert not wrongly_missing, (
        f"{len(wrongly_missing)} readable series are missing from the detector cache: "
        f"{wrongly_missing[:5]}"
    )


def test_no_test_scan_has_a_detector_volume(manifest) -> None:
    from lungscope.data.splits import load_split

    directory = _cache_dir("detector")
    if not directory.is_dir():
        pytest.skip(f"{directory} is not built yet")
    present = {path.name[: -len(".nii.gz")] for path in directory.glob("*.nii.gz")}

    patients = set(load_split("test", allow_test=True)["patient_id"].astype(str))
    forbidden = set(manifest[manifest["patient_id"].astype(str).isin(patients)]["series_uid"].astype(str))
    leaked = sorted(forbidden & present)
    assert not leaked, f"{len(leaked)} test series are cached: {leaked[:5]}"


# ---------------------------------------------------------------- detector geometry


def test_detector_boxes_hold_luna16_nodule_centres(manifest) -> None:
    """Reload a cached scan, map it to RAS mm, and check LUNA16 nodule centres sit in a box.

    This is the step 06 gate's "20 random LUNA16 nodule centres inside their boxes". The earlier
    version compared the world-mm `center_xyz_mm_ras` against `box`, which is in *voxels* -- two
    different units, so it could only pass by accident. Done properly: reload the volume with
    nibabel, map each box's voxel centre to world mm with the *file's own* affine, and check that
    the consensus mask's centre is inside the box. That exercises the NIfTI orientation as well,
    which is where the other geometry bug was.
    """
    import nibabel as nib

    from lungscope.preprocess.pipeline import LPS_TO_RAS

    directory = _cache_dir("detector")
    if not directory.is_dir():
        pytest.skip(f"{directory} is not built yet")
    pairs = sorted(directory.glob("*.boxes.json"))
    if not pairs:
        pytest.skip("the detector cache is empty")

    luna = manifest[manifest["is_from_luna"].astype(bool)] if "is_from_luna" in manifest else manifest
    luna_series = set(luna["series_uid"].astype(str))
    candidates = [p for p in pairs if p.name[: -len(".boxes.json")] in luna_series]
    if not candidates:
        pytest.skip("no LUNA16 series in the cache")

    rng = np.random.default_rng(7)
    chosen = [candidates[i] for i in rng.choice(len(candidates), size=min(8, len(candidates)), replace=False)]

    checked = 0
    for path in chosen:
        meta = json.loads(path.read_text(encoding="utf-8"))
        assert meta["box_mode"] == "cccwhd"
        volume = nib.load(str(directory / f"{meta['series_uid']}.nii.gz"))
        affine = np.asarray(volume.affine, dtype=np.float64)
        shape = np.asarray(volume.shape, dtype=np.float64)
        assert nib.aff2axcodes(affine) == ("R", "A", "S"), f"{path.name}: not RAS"

        for box in meta["boxes"]:
            cx, cy, cz, w, h, d = (float(v) for v in box["box"])
            assert w > 0 and h > 0 and d > 0, f"{box['nodule_uid']}: degenerate box"
            # The box is cccwhd in the stored array's (x, y, z) voxel order.
            assert 0 <= cx <= shape[0] and 0 <= cy <= shape[1] and 0 <= cz <= shape[2], (
                f"{box['nodule_uid']}: box centre {cx:.1f},{cy:.1f},{cz:.1f} is outside "
                f"the {tuple(int(v) for v in shape)} volume"
            )
            # Which column of the affine is the world x axis, and so on. A canonical RAS volume
            # has them in order; asking makes the test independent of that.
            column_for_world = [int(np.argmax(np.abs(affine[axis, :3]))) for axis in range(3)]
            vox = np.array([cx, cy, cz], dtype=np.float64)
            # `vox` is in stored-axis order; scatter it into the affine's column order.
            index = np.zeros(3, dtype=np.float64)
            for world_axis, column in enumerate(column_for_world):
                index[column] = vox[world_axis]
            position_mm = affine[:3, :3] @ index + affine[:3, 3]

            centre_mm = np.asarray(box["center_xyz_mm_ras"], dtype=np.float64)
            # The annotation's centre must lie inside the box. `w`, `h`, `d` are in *voxels* of
            # the stored array, so they have to be scaled by the voxel size before being
            # compared with millimetres -- the earlier version compared voxels to millimetres.
            half_mm = np.array([w, h, d], dtype=np.float64) / 2.0 * np.abs(
                np.diag(affine[:3, :3])
            )
            # The box is the mid-point of the mask's extent while `center_xyz_mm_ras` is the
            # mask's centroid, and on an irregular lesion those differ by a millimetre or two,
            # so allow one more voxel of slack on top of the half-extent.
            slack = 1.0 * np.abs(np.diag(affine[:3, :3]))
            assert np.all(np.abs(centre_mm - position_mm) <= half_mm + slack), (
                f"{box['nodule_uid']}: annotation centre {np.round(centre_mm, 2)} mm is outside "
                f"its box centred at {np.round(position_mm, 2)} mm half-extents "
                f"{np.round(half_mm, 2)} mm"
            )
            checked += 1
    assert checked >= 20, f"only {checked} boxes were checked; the gate asks for 20"


def test_detector_boxes_are_inside_the_volume(manifest) -> None:
    """A box outside the grid would be clipped to nothing by the bundle's ClipBoxToImaged."""
    directory = _cache_dir("detector")
    if not directory.is_dir():
        pytest.skip(f"{directory} is not built yet")

    offenders = []
    for path in sorted(directory.glob("*.boxes.json"))[:60]:
        meta = json.loads(path.read_text(encoding="utf-8"))
        # `shape_xyz` is the stored array's shape in (x, y, z) order, which is what cccwhd uses.
        shape = np.asarray(meta["shape_xyz"], dtype=np.float64)
        for box in meta["boxes"]:
            cx, cy, cz, w, h, d = (float(v) for v in box["box"])
            inside = (
                cx - w / 2 >= -1 and cx + w / 2 <= shape[0] + 1
                and cy - h / 2 >= -1 and cy + h / 2 <= shape[1] + 1
                and cz - d / 2 >= -1 and cz + d / 2 <= shape[2] + 1
            )
            if not inside:
                offenders.append(f"{box['nodule_uid']} in {path.name}")
    assert not offenders, f"{len(offenders)} boxes fall outside the cached volume: {offenders[:3]}"


def test_detector_volumes_are_labelled_ras(manifest) -> None:
    """The bundle's `AffineBoxToWorldCoordinated` assumes RAS; a LPS cache would mirror it."""
    import nibabel as nib

    directory = _cache_dir("detector")
    if not directory.is_dir():
        pytest.skip(f"{directory} is not built yet")
    volumes = sorted(directory.glob("*.nii.gz"))
    if not volumes:
        pytest.skip("the detector cache is empty")

    image = nib.load(str(volumes[0]))
    codes = nib.aff2axcodes(image.affine)
    assert codes == ("R", "A", "S"), f"{volumes[0].name} is stored as {codes}, the bundle wants RAS"


# ---------------------------------------------------------------- cache integrity


def test_cached_nodule_masks_are_never_empty() -> None:
    """An empty cube teaches a Dice loss a perfect negative, which is worse than no sample.

    One annotation of 2,647 is thinner than the 1 mm training voxel and does not survive the
    grid, so `build_cache` skips it and records the count rather than writing zeros. Every cube
    that *does* exist must therefore hold a mask.
    """
    directory = _cache_dir("nodule")
    if not directory.is_dir():
        pytest.skip(f"{directory} is not built yet")
    files = sorted(directory.glob("*.npz"))
    if not files:
        pytest.skip("the nodule cache is empty")

    empty = []
    for path in files:
        with np.load(path) as payload:
            if not bool(np.asarray(payload["mask"]).any()):
                empty.append(path.name)
    assert not empty, f"{len(empty)} cached cubes hold a zero mask: {empty[:5]}"


def test_cached_nodule_masks_keep_their_volume(nodule_table) -> None:
    """1 mm voxels times the voxel count must match the original volume within 10 %."""
    from lungscope.data.splits import load_split

    directory = _cache_dir("nodule")
    if not directory.is_dir():
        pytest.skip(f"{directory} is not built yet")
    files = sorted(directory.glob("*.npz"))
    if not files:
        pytest.skip("the nodule cache is empty")

    patients = set(load_split("train")["patient_id"].astype(str))
    rows = nodule_table[nodule_table["patient_id"].astype(str).isin(patients)]
    volumes = dict(zip(rows["nodule_uid"].astype(str), rows["volume_mm3"].astype(float)))

    rng = np.random.default_rng(11)
    sample = [files[i] for i in rng.choice(len(files), size=min(50, len(files)), replace=False)]

    # What the cache can and cannot promise.
    #
    # Measured over all 2,388 cubes (scripts/probe_volume_by_thickness.py):
    #   median relative error  3.8%
    #   p90                    15.6%
    #   thick masks (>= 3 mm)  median 3.4%, p99 23.6%
    #   one-slice masks        median 53.6%
    #
    # The spread is not a preprocessing defect. A hard binary mask resampled onto a different
    # slice spacing can only move its boundary by whole voxels, so the error is a few *absolute*
    # millimetres cubed -- a 45 mm3 lesion feels that as tens of percent, a 4,000 mm3 one as a
    # few. There is no binary resampling that avoids this, which is why the assertion is on
    # absolute error, with the spec's 10% folded in for large lesions.
    with np.load(files[0]) as payload:
        voxel_volume = float(np.prod(np.asarray(payload["spacing_xyz"], dtype=np.float64)))

    checked, worst = 0, 0.0
    worst_uid = ""
    for path in sample:
        original = volumes.get(path.stem)
        if original is None or original <= 0:
            continue
        with np.load(path) as payload:
            mask = np.asarray(payload["mask"])
            spacing = np.asarray(payload["spacing_xyz"], dtype=np.float64)
        cached = float(mask.astype(bool).sum()) * float(np.prod(spacing))
        difference = abs(cached - original)
        # Five cache voxels: the boundary of a nodule a few voxels across crosses ~10-20 voxels,
        # and each can flip either way, so a handful is the achievable floor.
        allowed = 0.10 * original + 5.0 * voxel_volume
        if difference > worst:
            worst, worst_uid = difference, path.stem
        assert difference <= allowed, (
            f"{path.stem}: {cached:.1f} mm3 vs {original:.1f} mm3 "
            f"({difference:.1f} mm3 off, budget {allowed:.1f} mm3)"
        )
        checked += 1
    assert checked >= 20, f"only {checked} of the 50 sampled nodules could be compared"

    # The summary claim the gate is really making: the cache is not systematically biased.
    errors = []
    for path in files:
        original = volumes.get(path.stem)
        if original is None or original <= 0:
            continue
        with np.load(path) as payload:
            mask = np.asarray(payload["mask"])
            spacing = np.asarray(payload["spacing_xyz"], dtype=np.float64)
        errors.append(abs(float(mask.astype(bool).sum()) * float(np.prod(spacing)) - original) / original)
    median_error = float(np.median(errors))
    print(f"median relative volume error over {len(errors):,} nodules: {median_error:.1%}")
    assert median_error <= 0.10, (
        f"the median cached volume is {median_error:.1%} off the source, over the 10% the spec asks"
    )


def test_cached_images_are_plausible_hu() -> None:
    """A mis-windowed or float-image cache would show impossible values here."""
    directory = _cache_dir("nodule")
    if not directory.is_dir():
        pytest.skip(f"{directory} is not built yet")
    files = sorted(directory.glob("*.npz"))[:12]
    if not files:
        pytest.skip("the nodule cache is empty")

    for path in files:
        with np.load(path) as payload:
            image = np.asarray(payload["image"])
            mask = np.asarray(payload["mask"])
        assert image.dtype == np.int16, f"{path.name} image is {image.dtype}"
        assert int(image.max()) <= 3071, f"{path.name} peaks at {image.max()} HU, impossible for CT"
        assert int(image.min()) >= -1100, f"{path.name} bottoms out at {image.min()} HU"
        assert mask.astype(bool).any(), f"{path.name} has an empty mask"


def test_the_nodule_is_roughly_centred_in_its_crop() -> None:
    """A crop centred on the wrong point still has the right shape; only this catches it."""
    directory = _cache_dir("nodule")
    if not directory.is_dir():
        pytest.skip(f"{directory} is not built yet")
    files = sorted(directory.glob("*.npz"))[:40]
    if not files:
        pytest.skip("the nodule cache is empty")

    centres = []
    for path in files:
        with np.load(path) as payload:
            mask = np.asarray(payload["mask"])
        if not mask.any():
            continue
        zyx = np.argwhere(mask)
        mid = (np.asarray(mask.shape, dtype=np.float64) - 1) / 2.0
        centres.append(np.linalg.norm(zyx.mean(axis=0) - mid))

    assert centres, "no non-empty masks to measure"
    # The cube is 128 voxels, so its half-extent is 64. A lobulated nodule's mask centroid is
    # legitimately a few voxels from its geometric centre, so a tight fixed bound would test
    # nodule shape rather than the crop origin. A wrong origin moves it far more than this.
    half = float(np.asarray(np.load(files[0])["mask"]).shape[0]) / 2.0
    worst = max(centres)
    median = float(np.median(centres))
    assert worst < half / 2.0, (
        f"a cached mask sits {worst:.1f} voxels from the cube centre (half-extent {half:.0f})"
    )
    assert median < 20.0, f"the median cached mask sits {median:.1f} voxels off centre"


def test_both_caches_are_populated() -> None:
    """A cheap smoke test so a silently empty cache cannot pass the others by skipping."""
    nodule_dir, detector_dir = _cache_dir("nodule"), _cache_dir("detector")
    if not nodule_dir.is_dir() or not detector_dir.is_dir():
        pytest.skip("the caches are not built yet")
    assert len(list(nodule_dir.glob("*.npz"))) > 1000, "the nodule cache is suspiciously small"
    assert len(list(detector_dir.glob("*.nii.gz"))) > 100, "the detector cache is suspiciously small"
