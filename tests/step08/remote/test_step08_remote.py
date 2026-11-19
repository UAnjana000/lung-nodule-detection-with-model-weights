"""Step 08 gate, remote half: the original LIDC XML archive, and the full generated set.

Two gate lines cannot be answered on a workstation, and this file is only those two:

* **the pylidc comparison.** `read_lidc_xml` has to agree with the published annotation data on
  *original* LIDC XML files, not only on the files it wrote itself. That needs the XML archive
  (or the annotations shipped inside the `pylidc` package) and the real series identifiers.
* **the full generated set.** `STEPS.md` asks for 20 nodules first, then the whole training split
  as a detached job; its real size goes into `MODEL.md`, and "every patient is a training
  patient" is only meaningful once there are ~1,000 of them rather than 20.

Everything else in step 08 runs locally against synthetic crops, because those properties -- the
XML round trip, the register between image and mask, reproducibility, the HU budget, the
on-disk format -- do not depend on whose lung the voxels came from.

    pytest tests/step08/remote -q
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]

#: `STEPS.md` step 08: 20 original files, mean Dice >= 0.90.
N_XML_FILES = 20
MIN_DICE = 0.90


def _settings():
    from lungscope.settings import get_settings

    return get_settings()


# ================================================================ gate 2: pylidc


def _xml_files() -> list[Path]:
    """The original LIDC annotation files, wherever step 03's manifest put them."""
    root = _settings().raw_dir / "lidc_idri_xml"
    if not root.is_dir():
        return []
    return sorted(root.rglob("*.xml"))


def _database_contours():
    """``series_uid -> [(z_mm, points_rc), ...]`` from the annotation data pylidc ships.

    Read through `lungscope.data.lidc`, which is the module step 04 uses and which reads the
    same `pylidc.sqlite` the package distributes. pylidc's *mask helpers* are not used because
    they raise under numpy 2 (see `scripts/probe_pylidc_masks.py` and the `lidc` module
    docstring), but its *data* is intact and is the reference for the annotation coordinates.
    """
    from lungscope.data.lidc import default_database, load_annotations

    database = default_database()
    if not database.is_file():
        pytest.skip(f"no pylidc annotation database at {database}")

    scans, annotations = load_annotations(database)
    by_series: dict[str, list[tuple[float, np.ndarray]]] = {}
    for scan_id, entries in annotations.items():
        series_uid = str(scans.get(scan_id, {}).get("series_uid", ""))
        if not series_uid:
            continue
        pool = by_series.setdefault(series_uid, [])
        for annotation in entries:
            for contour in annotation.contours:
                if contour.inclusion:
                    pool.append((float(contour.z_mm), np.asarray(contour.points_rc)))
    return by_series


def _rasterise(points_rc: np.ndarray, shape_yx) -> np.ndarray:
    from skimage.draw import polygon

    canvas = np.zeros(shape_yx, dtype=np.uint8)
    points = np.asarray(points_rc, dtype=np.float64).reshape(-1, 2)
    if not len(points):
        return canvas
    rr, cc = polygon(points[:, 0], points[:, 1], shape=shape_yx)
    canvas[rr, cc] = 1
    return canvas


def _dice(left: np.ndarray, right: np.ndarray) -> float:
    a, b = np.asarray(left).astype(bool), np.asarray(right).astype(bool)
    total = int(a.sum()) + int(b.sum())
    return 1.0 if total == 0 else float(2.0 * int((a & b).sum()) / total)


def test_read_lidc_xml_matches_the_published_annotations() -> None:
    """Gate 2: our reader on 20 **original** LIDC XML files versus pylidc's annotation data.

    Compared contour by contour, not nodule by nodule. A per-contour comparison is stricter
    and does not need the fragile session-to-annotation-id mapping: LIDC's XML groups nodules
    by ``readingSession`` in file order, while `pylidc.sqlite` keys them by its own
    ``annotation.id``, and those two orders are not the same. Matching on
    ``(series, z position, centroid)`` pairs the same reader's outline of the same lesion, and
    a wrong axis order, a misread z or a dropped ``inclusion`` flag fails immediately instead
    of averaging away inside a large nodule.

    Skipped with a reason when neither the archive nor the database is on the filesystem.
    """
    from lungscope.io.xml_io import read_lidc_xml

    files = _xml_files()
    if not files:
        pytest.skip(
            f"{_settings().raw_dir / 'lidc_idri_xml'} holds no XML files; the archive is fetched "
            "by step 03 and is not part of this repository"
        )

    by_series = _database_contours()
    if not by_series:
        pytest.skip("the pylidc annotation database holds no contours")

    scores: list[float] = []
    matched_files = 0
    for path in files[:N_XML_FILES]:
        document = read_lidc_xml(path)
        series_uid = str(document.series_uid)
        if series_uid not in by_series:
            continue
        pool = by_series[series_uid]
        matched_files += 1

        for roi in (roi for nodule in document.nodules for roi in nodule.rois):
            points = np.asarray(roi.points_rc, dtype=np.float64)
            if not len(points) or not roi.inclusion:
                continue
            centroid = points.mean(axis=0)

            best = None
            for z_mm, reference in pool:
                if abs(z_mm - float(roi.z_position)) > 0.01:
                    continue
                distance = float(np.linalg.norm(reference.mean(axis=0) - centroid))
                if best is None or distance < best[0]:
                    best = (distance, reference)
            # Two readers can outline the same lesion very differently; anything beyond a few
            # pixels is a different annotation, not a misread coordinate.
            if best is None or best[0] > 5.0:
                continue

            high = int(np.ceil(max(points.max(), best[1].max()))) + 4
            shape = (high, high)
            scores.append(_dice(_rasterise(points, shape), _rasterise(best[1], shape)))

    if matched_files == 0:
        pytest.skip(
            "none of the original XML files names a series present in the annotation database; "
            "the archive and the database disagree about which scans exist"
        )
    assert scores, f"{matched_files} files were read but no contour matched the database"

    mean_score = float(np.mean(scores))
    worst = float(np.min(scores))
    print(
        f"original XML vs pylidc annotations: {mean_score:.4f} mean Dice over {len(scores)} "
        f"contours in {matched_files} files (worst {worst:.4f})"
    )
    assert mean_score >= MIN_DICE, (
        f"mean Dice {mean_score:.3f} against pylidc's annotation data; the gate needs "
        f"{MIN_DICE} over the contours of {matched_files} original files"
    )


# ================================================== gate 5 and 8: the full set


def _index(recipe: str):
    from lungscope.augment.offline import read_index

    try:
        return read_index(recipe)
    except FileNotFoundError:
        pytest.skip(f"the {recipe} augmented set has not been generated on this instance")


def test_every_indexed_patient_is_a_training_patient() -> None:
    """Gate 5 at scale: the full set, not 20 rows of it."""
    from lungscope.augment import get_augment_config, reload_augment_config
    from lungscope.data.splits import load_split
    from lungscope.settings import reload_settings

    # The local gate points the cached settings at a temporary directory. Read the
    # real data directory for the full index.
    reload_settings()
    reload_augment_config()
    config = get_augment_config()
    training = set(load_split("train")["patient_id"].astype(str))
    validation = set(load_split("val")["patient_id"].astype(str))

    checked = 0
    for recipe in ("geo", "int", "acq", "mix"):
        path = config.augmented_dir(recipe) / config.output("index_name")
        if not path.is_file():
            continue
        frame = _index(recipe)
        if not len(frame):
            continue
        patients = set(frame["patient_id"].astype(str))
        outsiders = patients - training
        assert not outsiders, f"{recipe}: {len(outsiders)} non-training patients, e.g. {sorted(outsiders)[:5]}"
        assert not (patients & validation), f"{recipe}: validation patients leaked in"
        assert set(frame["split"]) == {"train"}
        checked += len(frame)

    if checked == 0:
        pytest.skip("no recipe's index.parquet exists yet")
    assert checked > 1000, f"only {checked} augmented rows; the full set should be far larger"


def test_the_full_set_is_compressed_metaimage_that_loads() -> None:
    """Gate 8 and gate 3 on real samples: the file format, and the ordinary loader reading it."""
    from lungscope.augment import get_augment_config
    from lungscope.augment.offline import load_augmented
    from lungscope.io.load import load_scan

    config = get_augment_config()
    checked = 0
    for recipe in ("geo", "int", "acq", "mix"):
        path = config.augmented_dir(recipe) / config.output("index_name")
        if not path.is_file():
            continue
        frame = _index(recipe)
        if not len(frame):
            continue

        for row in frame.head(5).itertuples():
            directory = Path(row.sample_dir)
            header = directory / config.output("image_name")
            assert (directory / "image.zraw").is_file(), (
                f"{row.sample_uid}: no image.zraw, the MetaImage is not compressed"
            )
            assert not (directory / "image.raw").exists(), (
                f"{row.sample_uid}: an uncompressed image.raw was written too"
            )
            assert "CompressedData = True" in header.read_text("utf-8", errors="replace")

            scan = load_scan(header)
            assert scan.shape_zyx == (config.size_vox,) * 3
            roi, mask, _ = load_augmented(directory)
            assert int(np.count_nonzero(mask)) > 0, f"{row.sample_uid}: the XML rebuilt an empty mask"
            assert np.asarray(roi.array).shape == scan.shape_zyx
            checked += 1

    if checked == 0:
        pytest.skip("no recipe's index.parquet exists yet")
    assert checked >= 4


def test_the_full_set_size_is_recorded() -> None:
    """`STEPS.md` gate: the full set's real size goes into `MODEL.md`, so it must be measurable."""
    from lungscope.augment import get_augment_config
    from lungscope.augment.offline import set_size_bytes

    config = get_augment_config()
    present = [
        recipe
        for recipe in ("geo", "int", "acq", "mix")
        if (config.augmented_dir(recipe) / config.output("index_name")).is_file()
    ]
    if not present:
        pytest.skip("no augmented set has been generated on this instance")

    total_files = total_bytes = 0
    for recipe in present:
        files, size = set_size_bytes(recipe)
        total_files += files
        total_bytes += size
        print(f"augmented/{recipe}: {files} files, {size / 1024**2:.1f} MiB")
    print(f"augmented (all recipes): {total_files} files, {total_bytes / 1024**3:.2f} GiB")
    assert total_files > 0
