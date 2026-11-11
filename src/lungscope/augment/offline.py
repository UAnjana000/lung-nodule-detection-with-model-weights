"""The on-disk augmented set: one folder per sample, with a transformed image and its XML.

Layout, from `ARCHITECTURE.md` section 5.5::

    <data>/augmented/<recipe>/<nodule_uid>_<k>/
        image.mhd + image.zraw    compressed MetaImage, int16 HU, valid geometry
        annotation.xml             LIDC structure, regenerated from the transformed mask
        meta.json                 source, recipe, seed, exact transform parameters

Why XML rather than a ``.npz`` mask: the whole point of step 08 is that the *same reader* loads
original and augmented data. A training script points `read_lidc_xml` at `annotation.xml` and
`load_scan` at `image.mhd`, which is exactly what it does for real LIDC data, so an augmented
sample cannot silently use a different convention from the real ones.

Two properties the gate checks and this module has to guarantee:

* **Reproducibility.** ``meta.json`` records the seed and every drawn parameter, and the
  parameter draw is a pure function of ``(seed, nodule_uid, k)``
  (:func:`lungscope.augment.derive_seed`). Regenerating a sample from its own ``meta.json``
  reproduces the array bit for bit.
* **Register.** The mask travels through the same warp as the image
  (:func:`lungscope.augment.online.apply_parameters`), and the XML is traced from the warped
  mask on the *same* geometry the image was written with. So the mask the XML rebuilds and the
  mask the transform produced are the same mask, not two masks that happen to be close.

The nodule crop comes from the step 06 cache (``load_nodule_cache``), not from a fresh DICOM
read: the cache is the documented input of every training step, so augmenting anything else
would produce a set the models cannot be trained on with the same pipeline.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from lungscope.augment import AugmentConfig, get_augment_config
from lungscope.augment.online import (
    apply_parameters,
    derive_seed,
    mean_inside,
    sample_parameters,
)
from lungscope.errors import BadGeometry

#: Columns of `index.parquet`. One row per written sample.
INDEX_COLUMNS = [
    "sample_uid",
    "nodule_uid",
    "patient_id",
    "series_uid",
    "split",
    "recipe",
    "k",
    "seed",
    "sample_dir",
    "image_path",
    "xml_path",
    "meta_path",
    "source_diameter_mm",
    "augmented_diameter_mm",
    "source_mean_hu",
    "augmented_mean_hu",
    "solidity",
    "calcification",
    "n_readers",
]


# ------------------------------------------------------------------ one sample


def sample_uid(nodule_uid: str, k: int) -> str:
    """The folder name. Stable, and readable in a directory listing."""
    return f"{nodule_uid}_{int(k)}"


def sample_dir(nodule_uid: str, recipe: str, k: int, *, config: AugmentConfig | None = None) -> Path:
    """Where one sample lives. The only place this path is built."""
    config = config or get_augment_config()
    return config.augmented_dir(recipe) / sample_uid(nodule_uid, k)


def _labels_from_cache(payload: dict) -> tuple[str | None, bool | None, int]:
    """`solidity`, `calcification`, `n_readers` from a cache payload, blanks as missing.

    The cache stores what step 04 resolved, and writes "None" for a missing label. A missing
    label must stay missing: `ARCHITECTURE.md` 5.3 is explicit that it is never a negative.
    """
    solidity = str(payload.get("solidity", ""))
    solidity = None if solidity in ("", "None", "nan") else solidity

    calcification = str(payload.get("calcification", ""))
    if calcification in ("", "None", "nan"):
        calc = None
    elif calcification in ("True", "true", "1"):
        calc = True
    elif calcification in ("False", "false", "0"):
        calc = False
    else:
        calc = None

    n_readers = int(payload["n_readers"]) if "n_readers" in payload else 0
    return solidity, calc, n_readers


def _ratings_for_xml(payload: dict) -> dict[str, int | None]:
    """The LIDC characteristic ratings to copy onto the augmented nodule.

    `ARCHITECTURE.md` 5.5: "Ratings are copied from the source nodule." They are derived from
    the cached label rather than invented: a 1-5 calcification rating means present and 6 means
    absent, and texture is the solidity bucket's representative value. A missing label becomes
    an empty element, which is how LIDC records "no rating", because a fabricated rating is a
    fabricated training label.
    """
    from lungscope.io.xml_io import CHARACTERISTICS  # noqa: PLC0415

    ratings: dict[str, int | None] = dict.fromkeys(CHARACTERISTICS, None)
    solidity, calcification, _ = _labels_from_cache(payload)

    ratings["texture"] = {"ggo": 1, "part_solid": 3, "solid": 5}.get(str(solidity))
    if calcification is True:
        ratings["calcification"] = 3
    elif calcification is False:
        ratings["calcification"] = 6
    return ratings


def _cache_payload(nodule_uid: str) -> dict:
    from lungscope.preprocess.pipeline import load_nodule_cache  # noqa: PLC0415

    return load_nodule_cache(nodule_uid)


def augmented_geometry(payload: dict):
    """The :class:`~lungscope.io.geometry.Roi` the cached crop was written with.

    Rebuilt from the cache's own recorded spacing/origin/direction rather than assumed, so a
    crop taken at a different spacing than today's config still loads correctly. The cache holds
    both the image and the mask geometry; the image's is the one an augmented sample keeps,
    because the mask is warped with the image and re-registered to it.
    """
    from lungscope.io.geometry import Roi  # noqa: PLC0415

    image = np.asarray(payload["image"])
    spacing = tuple(float(v) for v in payload["spacing_xyz"])
    origin = tuple(float(v) for v in payload["origin_xyz"])
    direction = np.asarray(payload["direction"], dtype=np.float64)
    center = (np.asarray(image.shape, dtype=np.float64) - 1.0) / 2.0
    return Roi(
        array=image,
        spacing_xyz=spacing,
        origin_xyz=origin,
        direction=direction,
        center_zyx=tuple(float(v) for v in center),
    )


def _write_compressed_mhd(path: Path, array: np.ndarray, geometry, *, level: int) -> Path:
    """Write ``(Z, Y, X)`` HU as a compressed MetaImage of the configured integer type.

    SimpleITK is used because it already owns MetaImage in this project
    (:func:`lungscope.io.load._load_mhd` reads the result) and because it derives the
    ``.zraw`` name and the geometry fields itself. Setting the compression on the writer is what
    produces ``image.zraw`` instead of a multi-megabyte uncompressed ``.raw``.

    Values are rounded, not truncated: a float-to-int cast drops the fraction and would bias
    every voxel down by half an HU, which is a systematic darkening no scanner produces. The
    clip guards the tails of a sharpening kernel, which can overshoot int16 at a lung edge.
    """
    import SimpleITK as sitk  # noqa: PLC0415

    values = np.asarray(array)
    if values.ndim != 3:
        raise BadGeometry(f"an augmented image must be 3-D, got shape {values.shape}")

    info = np.iinfo(np.int16)
    pixels = np.rint(np.clip(values, info.min, info.max)).astype(np.int16)

    image = sitk.GetImageFromArray(pixels)
    image.SetSpacing(tuple(float(v) for v in geometry.spacing_xyz))
    image.SetOrigin(tuple(float(v) for v in geometry.origin_xyz))
    image.SetDirection(tuple(float(v) for v in np.asarray(geometry.direction).ravel()))

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = sitk.ImageFileWriter()
    writer.SetFileName(str(path))
    writer.SetUseCompression(True)
    writer.SetCompressionLevel(int(level))
    writer.Execute(image)
    return path



def _read_compressed_mhd(path: Path) -> np.ndarray:
    """Read a MetaImage back as ``(Z, Y, X)`` int16, for the reproducibility check."""
    import SimpleITK as sitk  # noqa: PLC0415

    return np.asarray(sitk.GetArrayFromImage(sitk.ReadImage(str(path))), dtype=np.int16)


def _mask_diameter_mm(mask: np.ndarray, spacing_xyz) -> float:
    """Equivalent-sphere diameter of a mask. Used for the index, not for the gate.

    `ARCHITECTURE.md` 5.5: diameter is recomputed from the transformed mask, because zoom
    changes it. This is the same measure step 04 uses, so the two are comparable.
    """
    voxels = int(np.count_nonzero(np.asarray(mask)))
    if not voxels:
        return 0.0
    volume = voxels * float(np.prod(np.asarray(spacing_xyz, dtype=np.float64)))
    return float(2.0 * (3.0 * volume / (4.0 * np.pi)) ** (1.0 / 3.0))


def sample_seeds(seed: int, nodule_uid: str, k: int) -> tuple[int, int]:
    """``(draw_seed, apply_seed)`` for one sample.

    Two seeds, not one. The parameter draw and the application both consume randomness (the
    elastic displacement, the noise), so sharing one generator would make the state at the
    point of application depend on how many coins the draw flipped. Replaying a recorded draw
    skips those flips, so the replay would start somewhere else and reproduce a different noise
    field -- ``meta.json`` would then be decorative. Both seeds are pure functions of
    ``(seed, nodule_uid, k)``, which is what makes a sample reproducible and replayable.

    Exposed rather than inlined so the gate can reproduce a sample without re-deriving the
    scheme, and so a change to it is visible in one place.
    """
    draw_seed = derive_seed(seed, nodule_uid, int(k))
    return draw_seed, derive_seed(draw_seed, "apply")


def augment_nodule(
    nodule_uid: str,
    recipe: str,
    k: int,
    seed: int,
    *,
    payload: dict | None = None,
    parameters: dict | None = None,
    overwrite: bool = False,
    config: AugmentConfig | None = None,
) -> Path:
    """Write one augmented sample and return its folder.

    ``seed`` is the set-level seed. The per-sample generator is seeded from
    ``(seed, nodule_uid, k)``; the geometries and intensity drift follow. Rerunning with the
    same three values reproduces the same arrays, which is the gate line about `meta.json` and
    reproducibility.

    ``parameters`` replays a draw instead of sampling one. That is what makes ``meta.json``
    useful rather than decorative: the exact parameters it records can be fed back in to
    reproduce one sample in isolation, and the zoom gate can force a known zoom factor without
    hunting for a lucky draw.

    Resumable unless ``overwrite``: a folder that already holds all three files is returned
    untouched, so an interrupted set generation picks up where it stopped.
    """
    config = config or get_augment_config()
    if recipe not in config.raw["recipes"]:
        raise ValueError(f"unknown recipe {recipe!r}")
    if int(k) < 0:
        raise ValueError(f"k must be non-negative, got {k}")

    directory = sample_dir(nodule_uid, recipe, int(k), config=config)
    image_path = directory / config.output("image_name")
    xml_path = directory / config.output("xml_name")
    meta_path = directory / config.output("meta_name")
    if not overwrite and image_path.is_file() and xml_path.is_file() and meta_path.is_file():
        return directory

    payload = payload if payload is not None else _cache_payload(nodule_uid)
    image = np.asarray(payload["image"], dtype=np.float32)
    mask = np.asarray(payload["mask"]).astype(np.uint8)
    geometry = augmented_geometry(payload)

    sample_seed = derive_seed(seed, nodule_uid, int(k))
    # Two generators, not one: the parameter draw and the application both consume randomness
    # (elastic displacement, noise), and sharing a generator would make the *state at the point
    # of application* depend on how many coins the draw happened to flip. Replaying the
    # parameters from `meta.json` skips the draw entirely, so a shared generator would start
    # from a different state and reproduce a different noise field -- `meta.json` would then be
    # decorative. `sample_seeds` derives both from `(seed, nodule_uid, k)`.
    rng = np.random.default_rng(sample_seed)
    _, apply_seed = sample_seeds(seed, nodule_uid, int(k))
    apply_rng = np.random.default_rng(apply_seed)
    if parameters is None:
        parameters = sample_parameters(
            recipe,
            rng,
            profile=None,
            config=config,
        )

    # The step 06 cache is at 1 mm, and the config says so; using the cache's own spacing keeps
    # this correct if the crop size changes.
    transformed, transformed_mask = apply_parameters(
        image,
        mask,
        parameters,
        rng=apply_rng,
        pad_hu=config.pad_hu,
        spacing_zyx=geometry.spacing_xyz,
        config=config,
    )

    directory.mkdir(parents=True, exist_ok=True)
    _write_compressed_mhd(
        image_path, transformed, geometry, level=config.compression_level
    )

    # The XML is traced from the transformed mask on the grid the image was just written with,
    # so a reader that loads image.mhd and annotation.xml gets two arrays that agree.
    from lungscope.io.xml_io import write_mask_xml  # noqa: PLC0415

    write_mask_xml(
        xml_path,
        transformed_mask,
        geometry,
        patient_id=str(payload.get("patient_id", "")),
        ratings=_ratings_for_xml(payload),
        study_uid="",
        series_uid=str(payload.get("series_uid", "")),
    )

    meta = {
        "sample_uid": sample_uid(nodule_uid, int(k)),
        "nodule_uid": str(nodule_uid),
        "patient_id": str(payload.get("patient_id", "")),
        "series_uid": str(payload.get("series_uid", "")),
        "split": str(payload.get("split", "")),
        "recipe": str(recipe),
        "k": int(k),
        "seed": int(seed),
        "sample_seed": int(sample_seed),
        "parameters": parameters,
        "geometry": {
            "shape_zyx": [int(v) for v in transformed.shape],
            "spacing_xyz": [float(v) for v in geometry.spacing_xyz],
            "origin_xyz": [float(v) for v in geometry.origin_xyz],
            "direction": [float(v) for v in np.asarray(geometry.direction).ravel()],
        },
        "measurements": {
            "source_mean_hu": mean_inside(image, mask),
            "augmented_mean_hu": mean_inside(transformed, transformed_mask),
            "source_diameter_mm": _mask_diameter_mm(mask, geometry.spacing_xyz),
            "augmented_diameter_mm": _mask_diameter_mm(
                transformed_mask, geometry.spacing_xyz
            ),
        },
        "labels": {
            "solidity": _labels_from_cache(payload)[0],
            "calcification": _labels_from_cache(payload)[1],
            "n_readers": _labels_from_cache(payload)[2],
        },
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return directory


# --------------------------------------------------------------------- loading


def load_augmented(sample_dir_path) -> tuple[object, np.ndarray, dict]:
    """Read one sample as ``(roi, mask, labels)``, the same way real data is read.

    ``image.mhd`` goes through :func:`lungscope.io.load.load_scan` and ``annotation.xml``
    through :func:`lungscope.io.xml_io.read_lidc_xml` with that scan's geometry. Nothing here
    knows what an augmentation is: the returned objects are exactly what a training loader gets
    from an original LIDC nodule, which is the property the step 08 gate is checking.

    ``labels`` carries the characterisation the XML does not hold as a signal -- solidity,
    calcification, n_readers -- plus the source, recipe and seed from ``meta.json``.
    """
    directory = Path(sample_dir_path)
    if not directory.is_dir():
        raise FileNotFoundError(f"no augmented sample at {directory}")

    config = get_augment_config()
    image_path = directory / config.output("image_name")
    xml_path = directory / config.output("xml_name")
    meta_path = directory / config.output("meta_name")
    for path in (image_path, xml_path):
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing; the sample is incomplete")

    from lungscope.io.load import load_scan  # noqa: PLC0415
    from lungscope.io.geometry import Roi  # noqa: PLC0415
    from lungscope.io.xml_io import read_lidc_xml  # noqa: PLC0415

    scan = load_scan(image_path)
    center = (np.asarray(scan.shape_zyx, dtype=np.float64) - 1.0) / 2.0
    roi = Roi(
        array=np.asarray(scan.array, dtype=np.int16),
        spacing_xyz=scan.spacing_xyz,
        origin_xyz=scan.origin_xyz,
        direction=scan.direction,
        center_zyx=tuple(float(v) for v in center),
    )

    document = read_lidc_xml(xml_path, geometry=scan)
    nodule = document.nodules[0] if document.nodules else None
    mask = (
        np.asarray(nodule.mask, dtype=np.uint8)
        if nodule is not None and nodule.mask is not None
        else np.zeros(scan.shape_zyx, dtype=np.uint8)
    )

    labels: dict = {}
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        labels = {
            "sample_uid": meta.get("sample_uid", directory.name),
            "nodule_uid": meta.get("nodule_uid", ""),
            "patient_id": meta.get("patient_id", ""),
            "series_uid": meta.get("series_uid", ""),
            "split": meta.get("split", ""),
            "recipe": meta.get("recipe", ""),
            "k": meta.get("k"),
            "seed": meta.get("seed"),
            "sample_seed": meta.get("sample_seed"),
            **(meta.get("labels") or {}),
        }
    if nodule is not None:
        labels.setdefault("ratings", dict(nodule.ratings))
    return roi, mask, labels


# ------------------------------------------------------------- the whole set


def training_nodules(config: AugmentConfig | None = None):
    """The nodule table restricted to training patients. The only patient filter in step 08.

    `STEPS.md` step 08: the augmented set is training split only, zero val or test. The filter
    is applied to the patient list from `splits/train.csv`, never re-derived from the manifest,
    so the frozen split remains the single source of truth.
    """
    from lungscope.data.build_nodules import load_nodules  # noqa: PLC0415
    from lungscope.data.splits import load_split  # noqa: PLC0415
    from lungscope.settings import get_settings  # noqa: PLC0415

    config = config or get_augment_config()
    patients = set(load_split("train")["patient_id"].astype(str))
    table = load_nodules(get_settings().repo_root / "data" / "nodules.parquet")
    table = table[table["patient_id"].astype(str).isin(patients)].copy()
    table["split"] = "train"
    return table


def generate_augmented_set(
    recipe: str,
    k: int | None = None,
    *,
    limit: int | None = None,
    overwrite: bool = False,
    config: AugmentConfig | None = None,
    verbose: bool = True,
):
    """Write ``k`` augmented samples per training nodule and the recipe's ``index.parquet``.

    Training split only: :func:`training_nodules` is the filter, and it reads
    `splits/train.csv`. ``limit`` takes the first N nodules, which is how the gate runs on 20
    before the full detached job.

    Returns the index as a DataFrame, and writes it to ``<data>/augmented/<recipe>/index.parquet``.
    Rows are one per sample, in a stable order, so two runs with the same seed produce the same
    file.
    """
    import pandas as pd  # noqa: PLC0415

    config = config or get_augment_config()
    if recipe not in config.raw["recipes"]:
        raise ValueError(f"unknown recipe {recipe!r}")
    if recipe == "none":
        raise ValueError(
            "recipe 'none' has nothing to write; it is the no-augmentation baseline"
        )

    count = int(config.k if k is None else k)
    seed = int(config.seed)
    table = training_nodules(config)
    if limit is not None:
        table = table.head(int(limit))
    if not len(table):
        raise RuntimeError("the nodule table holds no training patients")

    rows = []
    written = skipped = failed = 0
    for index, row in enumerate(table.itertuples(), start=1):
        nodule_uid = str(row.nodule_uid)
        try:
            payload = _cache_payload(nodule_uid)
        except FileNotFoundError:
            # No step 06 cache for this nodule: it cannot be augmented without re-reading the
            # DICOM series, and inventing a crop here would disagree with training.
            failed += count
            continue

        for k_index in range(count):
            directory = sample_dir(nodule_uid, recipe, k_index, config=config)
            existed = (directory / config.output("meta_name")).is_file()
            try:
                directory = augment_nodule(
                    nodule_uid,
                    recipe,
                    k_index,
                    seed,
                    payload=payload,
                    overwrite=overwrite,
                    config=config,
                )
            except Exception as exc:  # noqa: BLE001 - one bad sample must not stop the set
                failed += 1
                if verbose:
                    print(f"  skip {nodule_uid}_{k_index}: {type(exc).__name__}: {exc}")
                continue

            if existed and not overwrite:
                skipped += 1
            else:
                written += 1

            meta_path = directory / config.output("meta_name")
            meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
            measurements = meta.get("measurements", {})
            labels = meta.get("labels", {})
            rows.append(
                {
                    "sample_uid": sample_uid(nodule_uid, k_index),
                    "nodule_uid": nodule_uid,
                    "patient_id": str(row.patient_id),
                    "series_uid": str(row.series_uid),
                    "split": "train",
                    "recipe": str(recipe),
                    "k": int(k_index),
                    "seed": seed,
                    "sample_dir": str(directory),
                    "image_path": str(directory / config.output("image_name")),
                    "xml_path": str(directory / config.output("xml_name")),
                    "meta_path": str(meta_path),
                    "source_diameter_mm": measurements.get("source_diameter_mm"),
                    "augmented_diameter_mm": measurements.get("augmented_diameter_mm"),
                    "source_mean_hu": measurements.get("source_mean_hu"),
                    "augmented_mean_hu": measurements.get("augmented_mean_hu"),
                    "solidity": labels.get("solidity"),
                    "calcification": labels.get("calcification"),
                    "n_readers": labels.get("n_readers"),
                }
            )

        if verbose and index % 50 == 0:
            print(f"  {index}/{len(table)} nodules, {written} written, {skipped} present")

    frame = pd.DataFrame(rows, columns=INDEX_COLUMNS)
    frame = frame.sort_values(["nodule_uid", "k"], kind="stable").reset_index(drop=True)

    out_dir = config.augmented_dir(recipe)
    out_dir.mkdir(parents=True, exist_ok=True)
    index_path = out_dir / config.output("index_name")
    frame.to_parquet(index_path, index=False)

    if verbose:
        print(
            f"augmented set ({recipe}, k={count}): {written} written, {skipped} already "
            f"present, {failed} failed -> {index_path}"
        )
    return frame


def set_size_bytes(recipe: str, *, config: AugmentConfig | None = None) -> tuple[int, int]:
    """``(file count, total bytes)`` of one recipe's folder, for `MODEL.md`'s size record."""
    config = config or get_augment_config()
    directory = config.augmented_dir(recipe)
    if not directory.is_dir():
        return 0, 0
    files = [p for p in directory.rglob("*") if p.is_file()]
    return len(files), sum(p.stat().st_size for p in files)


def clear_augmented_set(recipe: str, *, config: AugmentConfig | None = None) -> None:
    """Remove one recipe's output. Used by the gate before regenerating a sample."""
    config = config or get_augment_config()
    directory = config.augmented_dir(recipe)
    if directory.is_dir():
        shutil.rmtree(directory)


def read_index(recipe: str, *, config: AugmentConfig | None = None):
    """The recipe's ``index.parquet``. Missing is an error, not an empty frame."""
    import pandas as pd  # noqa: PLC0415

    config = config or get_augment_config()
    path = config.augmented_dir(recipe) / config.output("index_name")
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; run generate_augmented_set first")
    return pd.read_parquet(path)


__all__ = [
    "INDEX_COLUMNS",
    "augment_nodule",
    "augmented_geometry",
    "clear_augmented_set",
    "generate_augmented_set",
    "load_augmented",
    "read_index",
    "sample_dir",
    "sample_seeds",
    "sample_uid",
    "set_size_bytes",
    "training_nodules",
]
