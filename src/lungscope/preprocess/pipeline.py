"""Deterministic model inputs and the two caches.

The point of this module is that training and inference see **identical** arrays. That is
achieved by computing every crop the same way from `configs/preprocess.yaml`:
:func:`window_hu` and :func:`crop_at` are the only places a voxel value or a crop offset is
decided, and both the cache builder and the live inference path call them.

Conventions, from `ARCHITECTURE.md` §4:
* arrays are ``(Z, Y, X)`` int16 HU;
* points are ``(x, y, z)`` millimetres, LPS;
* index arithmetic goes through :mod:`lungscope.io.geometry`, never here.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from lungscope.config import get_config
from lungscope.io.geometry import Roi, Scan, crop_roi

#: Keys written into every nodule cache file. The gate reads them by name.
NODULE_CACHE_KEYS = (
    "image",
    "mask",
    "spacing_xyz",
    "origin_xyz",
    "direction",
    "center_xyz_mm",
    "nodule_uid",
    "series_uid",
    "patient_id",
    "split",
)


def window_hu(array, lo: float, hi: float, *, dtype=np.float32) -> np.ndarray:
    """Map HU to 0..1 over ``[lo, hi]``, clipping outside the window.

    This is the same operation as MONAI's ``ScaleIntensityRanged`` with ``clip=True``::

        out = (clip(x, lo, hi) - lo) / (hi - lo)

    ``-1000`` HU under a ``-1000..400`` window becomes exactly ``0.0`` and ``+400`` exactly
    ``1.0``. Values outside cannot exceed those bounds, which is what the gate checks.
    """
    lo = float(lo)
    hi = float(hi)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        raise ValueError(f"a window needs finite lo < hi, got ({lo}, {hi})")
    values = np.asarray(array, dtype=np.float32)
    np.clip(values, lo, hi, out=values)
    values -= lo
    values /= hi - lo
    return values.astype(dtype, copy=False)


def _as_int16(array) -> np.ndarray:
    return np.rint(np.asarray(array, dtype=np.float32)).astype(np.int16)


def _fit_cube(array: np.ndarray, size: int, *, is_mask: bool, pad_value: float) -> np.ndarray:
    """Centre-crop or centre-pad the last three axes to ``size``.

    Padding is **centred**, unlike :func:`lungscope.io.geometry._fit_shape` which pads at the
    high end. That difference matters: these crops are built around a nodule, so an odd pad
    on one side would shift the lesion away from the image centre.
    """
    have = np.asarray(array.shape)
    if np.any(have > size):
        start = (have - size) // 2
        index = tuple(slice(int(s), int(s) + size) for s in start)
        array = array[index]
        have = np.asarray(array.shape)
    if np.all(have == size):
        return array
    pad = [(int((size - h) // 2), int(size - h - (size - h) // 2)) for h in have]
    mode = "constant"
    return np.pad(
        array,
        pad,
        mode=mode,
        constant_values=0 if is_mask else pad_value,
    )


def crop_at(
    scan: Scan,
    center_xyz_mm,
    size_vox: int,
    spacing_xyz,
    *,
    is_mask: bool = False,
    pad_hu: float | None = None,
) -> Roi:
    """A cube crop centred on a world point. Thin wrapper so the pad default is in one place.

    ``is_mask`` matters and is passed through: masks are resampled nearest-neighbour, images
    linearly. The first version accepted the flag and dropped it, so every mask was smoothed --
    which erased a one-slice-thick lesion completely.
    """
    config = get_config()
    pad = config.pad_hu if pad_hu is None else float(pad_hu)
    return crop_roi(
        scan,
        center_xyz_mm,
        size_vox,
        spacing_xyz,
        pad_hu=pad,
        is_mask=is_mask,
    )


def make_segmenter_input(roi) -> np.ndarray:
    """The segmenter's input: ``(1, 96, 96, 96)`` float32 in 0..1.

    Dirty input (int16 HU, any crop size) is accepted and brought to the documented shape, so
    a detector box that is a few millimetres off still produces a valid tensor.
    """
    config = get_config()
    lo, hi = config.segmenter_window
    array = getattr(roi, "array", roi)
    cube = _fit_cube(np.asarray(array, dtype=np.int16), config.segmenter_size_vox, is_mask=False,
                     pad_value=-1000.0)
    return window_hu(cube, lo, hi)[None, ...]


def make_classifier_input(roi) -> np.ndarray:
    """The classifier's input: ``(2, 64, 64, 64)`` float32, each channel in 0..1.

    Channel 0 is the wide window and channel 1 the narrow one, in the order
    `preprocess.yaml`'s ``classifier_input.channels`` lists them.
    """
    config = get_config()
    array = getattr(roi, "array", roi)
    cube = _fit_cube(np.asarray(array, dtype=np.int16), config.classifier_size_vox, is_mask=False,
                     pad_value=-1000.0)
    channels = [window_hu(cube, lo, hi) for lo, hi in config.classifier_windows]
    return np.stack(channels, axis=0)


# ---------------------------------------------------------------- nodule table


def load_nodules(path: Path | None = None):
    """The step 04 nodule table. Imported here so callers do not reach for the module."""
    from lungscope.data.build_nodules import load_nodules as _load

    from lungscope.settings import get_settings

    return _load(Path(path or (get_settings().repo_root / "data" / "nodules.parquet")))


def load_mask_npz(path: Path) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Read one step 04 consensus mask: ``(mask, affine, spacing_xyz)``."""
    with np.load(Path(path)) as payload:
        mask = np.asarray(payload["mask"]).astype(np.uint8)
        affine = np.asarray(payload["affine"], dtype=np.float64)
        spacing = tuple(float(v) for v in payload["spacing_xyz"])
    if mask.ndim != 3:
        raise ValueError(f"{path} holds a {mask.shape} mask, expected 3-D")
    return mask, affine, spacing


def load_mask_geometry(path: Path) -> dict:
    """The mask's own geometry, read from the file rather than reconstructed.

    `_save_mask` (step 04) stores `origin_xyz` and `direction` beside the mask, so there is no
    reason to invert anything here. `scripts/probe_mask_affine.py` confirms that
    ``affine == direction @ diag(spacing_xyz) @ FLIP`` for real files, i.e. the stored
    `direction` is exactly what `Scan.direction` expects.
    """
    with np.load(Path(path)) as payload:
        missing = [
            key for key in ("mask", "spacing_xyz", "origin_xyz", "direction") if key not in payload
        ]
        if missing:
            raise KeyError(f"{path} is missing {missing}")
        geometry = {
            "mask": np.asarray(payload["mask"]).astype(np.uint8),
            "spacing_xyz": tuple(float(v) for v in payload["spacing_xyz"]),
            "origin_xyz": tuple(float(v) for v in payload["origin_xyz"]),
            "direction": np.asarray(payload["direction"], dtype=np.float64),
        }
    if geometry["mask"].ndim != 3:
        raise ValueError(f"{path} holds a {geometry['mask'].shape} mask, expected 3-D")
    return geometry


def mask_scan_from_file(path: Path, series_uid: str = "") -> Scan:
    """A :class:`Scan` around a step 04 mask, using the geometry stored beside it."""
    geometry = load_mask_geometry(path)
    return Scan(
        array=geometry["mask"].astype(np.int16),
        spacing_xyz=geometry["spacing_xyz"],
        origin_xyz=geometry["origin_xyz"],
        direction=geometry["direction"],
        series_uid=series_uid or Path(path).stem,
        source_format="mask",
    )


def _mask_scan(mask: np.ndarray, affine: np.ndarray, spacing_xyz, series_uid: str) -> Scan:
    """Wrap a step 04 mask in the geometry it was written with, so it can be cropped.

    ``affine`` from `_save_mask` is the documented ``(z, y, x) -> (x, y, z) mm`` matrix, i.e.
    ``direction @ diag(spacing_xyz) @ FLIP``. All that is needed is to split it back into the
    fields `Scan` wants: the affine's column 3 *is* the origin, and ``direction`` is the linear
    part with the spacing and the axis flip divided out.

    The first version wrote ``affine[:3,:3] @ diag(1/spacing[::-1])``, which omits the FLIP and
    leaves the axes rotated. The crop still landed on the right world point -- which is why the
    cube centre measured 0.00 mm off -- but every mask voxel was read from the wrong place, so a
    128-voxel cube reported 573,440 mask voxels and a 46 mm centroid offset. Prefer
    `mask_scan_from_file`; this helper exists for when only the affine is at hand.
    """
    linear = np.asarray(affine, dtype=np.float64)[:3, :3]
    spacing = np.asarray(spacing_xyz, dtype=np.float64)
    flip = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    return Scan(
        array=mask.astype(np.int16),
        spacing_xyz=tuple(float(v) for v in spacing_xyz),
        origin_xyz=tuple(float(v) for v in np.asarray(affine, dtype=np.float64)[:3, 3]),
        direction=linear @ np.linalg.inv(np.diag(spacing) @ flip),
        series_uid=series_uid,
        source_format="mask",
    )


def nodule_cache_path(nodule_uid: str) -> Path:
    return get_config().cache_dir("nodule") / f"{nodule_uid}.npz"


def build_cache(split: str) -> None:
    """Write a 128 mm 1 mm cube of image and mask per nodule in `split`.

    Resumable: an existing file with the promised keys is left alone, so an interrupted run
    picks up where it stopped. Refuses ``"test"`` -- `STEPS.md` is explicit that no test item
    is cached, and `load_split` enforces the same rule elsewhere.
    """
    if split == "test":
        raise PermissionError(
            "the test split is not cached; step 06 caches train and val only"
        )

    from lungscope.data.splits import load_split
    from lungscope.io.load import load_scan

    config = get_config()
    out_dir = config.cache_dir("nodule")
    out_dir.mkdir(parents=True, exist_ok=True)

    patients = set(load_split(split)["patient_id"].astype(str))
    table = load_nodules()
    rows = table[table["patient_id"].astype(str).isin(patients)]
    if not len(rows):
        raise RuntimeError(f"the nodule table holds nothing for the {split} patients")

    by_series = {uid: group for uid, group in rows.groupby("series_uid")}
    written = skipped = failed = unrepresentable = 0
    for index, (series_uid, group) in enumerate(sorted(by_series.items()), start=1):
        pending = [
            row for row in group.itertuples()
            if not _cache_is_complete(nodule_cache_path(row.nodule_uid))
        ]
        if not pending:
            skipped += len(group)
            continue

        try:
            scan = load_scan(Path(str(_series_path(str(series_uid)))))
        except Exception:  # noqa: BLE001 - a bad series must not stop the run
            failed += len(pending)
            continue

        for row in pending:
            # Each nodule has its *own* mask file. Reading one mask per series and reusing it --
            # which the first version did via `group.iloc[0]` -- crops the wrong lesion for every
            # nodule after the first: 579 series hold 2,348 nodules, so 802 cubes came out empty.
            mask_path = Path(str(row.mask_path))
            if not mask_path.is_file():
                failed += 1
                continue
            try:
                mask, affine, mask_spacing = load_mask_npz(mask_path)
                mask_scan = _mask_scan(mask, affine, mask_spacing, str(series_uid))
                center = (
                    float(row.center_x_mm),
                    float(row.center_y_mm),
                    float(row.center_z_mm),
                )
                image_roi = crop_at(
                    scan, center, config.nodule_size_vox, config.nodule_spacing_xyz
                )
                mask_roi = crop_at(
                    mask_scan,
                    center,
                    config.nodule_size_vox,
                    config.nodule_spacing_xyz,
                    is_mask=True,
                )
                # A 1 mm grid cannot hold a lesion thinner than 1 mm, and point sampling can
                # miss such a slice entirely (it is 1 of 2,647 annotations). Writing a cube of
                # zeros would be worse than skipping: a Dice loss reads it as a perfect negative
                # and teaches the segmenter to miss that lesion. Skip and count it instead.
                if not bool(np.asarray(mask_roi.array, dtype=np.int16).any()):
                    print(
                        f"  {row.nodule_uid}: skipped, the mask does not survive the "
                        f"{config.nodule_spacing_xyz[0]} mm grid",
                        flush=True,
                    )
                    unrepresentable += 1
                    continue
                _write_nodule(
                    nodule_cache_path(row.nodule_uid),
                    image_roi,
                    mask_roi,
                    row,
                    split,
                    compress_level=config.compress_level,
                )
            except Exception as exc:  # noqa: BLE001 - one bad nodule must not stop the run
                print(f"  {row.nodule_uid}: {type(exc).__name__}: {exc}", flush=True)
                failed += 1
                continue
            written += 1
        if index % 25 == 0:
            print(f"  {index}/{len(by_series)} series, {written} written, {skipped} skipped")

    print(
        f"nodule cache ({split}): {written} written, {skipped} already present, "
        f"{unrepresentable} not representable on the {config.nodule_spacing_xyz[0]} mm grid, "
        f"{failed} skipped for a missing scan or mask -> {out_dir}"
    )


def _series_path(series_uid: str) -> Path:
    """Where the step 03 manifest says this series lives.

    Looked up by `series_uid` alone. The first version also selected `scan_id`, which the
    manifest does not have -- that column lives on the nodule table -- so `read_parquet`
    raised and every nodule was counted as a missing scan.
    """
    import pandas as pd

    from lungscope.settings import get_settings

    manifest = get_settings().manifests_dir / "scans.parquet"
    frame = pd.read_parquet(manifest, columns=["series_uid", "path"])
    hit = frame[frame["series_uid"].astype(str) == str(series_uid)]
    if not len(hit):
        raise FileNotFoundError(f"{series_uid} is not in the manifest")
    return Path(str(hit.iloc[0]["path"]))


def _cache_is_complete(path: Path) -> bool:
    """True when the file exists and carries every key a consumer will ask for."""
    if not path.is_file():
        return False
    try:
        with np.load(path) as payload:
            missing = [key for key in NODULE_CACHE_KEYS if key not in payload]
    except Exception:  # noqa: BLE001 - a truncated file is simply rebuilt
        return False
    return not missing


def _write_nodule(path, image_roi, mask_roi, row, split: str, *, compress_level: int) -> None:
    """One `.npz`: the image cube, the mask cube, and both geometries."""
    np.savez_compressed(
        path,
        image=np.asarray(image_roi.array, dtype=np.int16),
        mask=np.asarray(mask_roi.array, dtype=np.uint8),
        spacing_xyz=np.asarray(image_roi.spacing_xyz, dtype=np.float64),
        origin_xyz=np.asarray(image_roi.origin_xyz, dtype=np.float64),
        direction=np.asarray(image_roi.direction, dtype=np.float64),
        mask_spacing_xyz=np.asarray(mask_roi.spacing_xyz, dtype=np.float64),
        mask_origin_xyz=np.asarray(mask_roi.origin_xyz, dtype=np.float64),
        center_xyz_mm=np.asarray(
            [float(row.center_x_mm), float(row.center_y_mm), float(row.center_z_mm)],
            dtype=np.float64,
        ),
        nodule_uid=np.asarray(str(row.nodule_uid)),
        series_uid=np.asarray(str(row.series_uid)),
        patient_id=np.asarray(str(row.patient_id)),
        split=np.asarray(split),
        solidity=np.asarray(str(row.solidity)),
        calcification=np.asarray(str(row.calcification)),
        diameter_mm=np.asarray(float(row.diameter_mm)),
        # The source grid's volume, kept for provenance. It is not what the crop holds: 0.7 mm
        # source voxels resampled to 1 mm cannot preserve a voxel *count*, only the volume, and
        # a lesion thinner than one output voxel cannot preserve either. The cached volume is
        # `mask.sum() * prod(spacing_xyz)`, which is what the gate compares.
        source_volume_mm3=np.asarray(float(row.volume_mm3)),
        volume_mm3=np.asarray(
            float(np.asarray(mask_roi.array, dtype=np.uint8).astype(bool).sum())
            * float(np.prod(np.asarray(mask_roi.spacing_xyz, dtype=np.float64)))
        ),
        n_voxels=np.asarray(int(np.asarray(mask_roi.array, dtype=np.uint8).astype(bool).sum())),
        compress_level=np.asarray(int(compress_level)),
    )


def load_nodule_cache(nodule_uid: str) -> dict:
    """Read one cache entry into a dict. Used by the step 06 gate and by training."""
    path = nodule_cache_path(nodule_uid)
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; run build_cache first")
    with np.load(path) as payload:
        return {key: payload[key] for key in payload.files}


# ---------------------------------------------------------------- detector cache


def _ras_geometry(scan: Scan, spacing_xyz) -> tuple[np.ndarray, np.ndarray]:
    """Resample to the bundle's grid and give the affine that grid needs.

    The bundle's preprocessing is ``Orientationd(axcodes="RAS")`` followed by
    ``Spacingd(pixdim=...)``, and it reports boxes in RAS millimetres
    (``affine_lps_to_ras: true``). Our scans are DICOM LPS, so this function is the single
    place the two conventions meet. Returns ``(array_zyx, affine)`` where ``affine`` maps a
    ``(z, y, x)`` index of the returned array to RAS ``(x, y, z)`` millimetres.
    """
    from lungscope.io.geometry import resample

    resampled = resample(scan, spacing_xyz)

    # Reuse the resampled scan's own affine rather than rebuilding the index math here. The
    # first version wrote `direction @ diag(spacing_xyz[::-1])`, which drops the
    # `(z, y, x) -> (x, y, z)` permutation that Scan.affine applies with FLIP. It still
    # inverted consistently, so a round-trip check passed, but it landed every point on the
    # wrong voxel: the phantom's three spheres all read back as body (40 HU).
    to_ras = np.eye(4, dtype=np.float64)
    to_ras[:3, :3] = LPS_TO_RAS
    affine = to_ras @ resampled.affine
    return np.asarray(resampled.array, dtype=np.int16), affine


#: ``(x, y, z)`` LPS -> ``(x, y, z)`` RAS: negate the two in-plane axes.
LPS_TO_RAS = np.diag([-1.0, -1.0, 1.0])


def make_ras(scan: Scan) -> Scan:
    """The scan re-expressed in RAS, at its own spacing and without interpolation.

    Used by the phantom test and by anything that wants to check a cached detector volume
    against the bundle's convention. Negating the first two world axes negates the first two
    index axes only when the direction matrix is the identity, which is the case for the
    phantom and for every LIDC series after `load_scan` orders the slices.
    """
    array = np.asarray(scan.array, dtype=np.int16)
    flipped = np.flip(array, axis=(1, 2)) if _is_identity(scan.direction) else array
    direction = LPS_TO_RAS @ np.asarray(scan.direction, dtype=np.float64)
    origin = LPS_TO_RAS @ np.asarray(scan.origin_xyz, dtype=np.float64)
    return scan.with_array(
        np.ascontiguousarray(flipped),
        spacing_xyz=scan.spacing_xyz,
        origin_xyz=tuple(float(v) for v in origin),
        direction=direction,
    )


def _is_identity(direction) -> bool:
    return bool(np.allclose(np.asarray(direction, dtype=np.float64), np.eye(3), atol=1e-9))


def boxes_for_series(table, series_uid: str, affine_of_stored_array) -> list[dict]:
    """Nodule boxes in the bundle's ``cccwhd`` mode, in voxels of the cached grid.

    ``cccwhd`` is MONAI's centre + width/height/depth, in that axis order (x, y, z). A box is
    built from the consensus-mask extent for that nodule, not from the diameter, so a lobulated
    lesion gets a box that actually contains it.

    ``affine_of_stored_array`` must describe the volume **as written**, i.e. the affine
    `_write_nifti` returns after reorientation. Nothing here assumes an axis order: the affine is
    inverted and the extent is taken in its own columns, so this is correct for ``(Z, Y, X)`` and
    for canonical RAS ``(X, Y, Z)`` alike. The columns are mapped to ``(x, y, z)`` by asking which
    axis each column points along, which is what the affine is for.
    """
    affine = np.asarray(affine_of_stored_array, dtype=np.float64)
    inverse = np.linalg.inv(affine[:3, :3])
    origin_ras = affine[:3, 3]

    # Which stored axis is the world x, y and z axis? For a canonical RAS volume this is
    # (0, 1, 2); for a (Z, Y, X) volume it is (2, 1, 0).
    linear = affine[:3, :3]
    axis_for_world = [int(np.argmax(np.abs(linear[world_axis]))) for world_axis in range(3)]

    rows = table[table["series_uid"].astype(str) == str(series_uid)]
    boxes = []
    for row in rows.itertuples():
        mask_path = Path(str(row.mask_path))
        if not mask_path.is_file():
            continue
        mask, mask_affine, _spacing = load_mask_npz(mask_path)
        zyx = np.argwhere(mask > 0)
        if not len(zyx):
            continue
        # Mask voxel extent -> world LPS mm -> bundle RAS mm -> voxels of the cached grid.
        affine_mask = np.asarray(mask_affine, dtype=np.float64)
        world = zyx @ affine_mask[:3, :3].T + affine_mask[:3, 3]
        ras = world @ LPS_TO_RAS.T
        vox = (ras - origin_ras) @ inverse.T  # one row per mask voxel, in the stored axis order

        lo = vox.min(axis=0)
        hi = vox.max(axis=0) + 1.0
        center = (lo + hi) / 2.0
        extent = hi - lo
        # Reorder the stored axes into world (x, y, z) order for cccwhd.
        center_xyz = np.asarray([center[axis] for axis in axis_for_world], dtype=np.float64)
        extent_xyz = np.asarray([extent[axis] for axis in axis_for_world], dtype=np.float64)
        boxes.append(
            {
                "nodule_uid": str(row.nodule_uid),
                "box": [float(v) for v in (*center_xyz, *extent_xyz)],
                "box_mode": "cccwhd",
                "center_xyz_mm_ras": [float(v) for v in (ras.mean(axis=0))],
                "diameter_mm": float(row.diameter_mm),
                "n_readers": int(row.n_readers),
                "solidity": str(row.solidity),
                "calcification": str(row.calcification),
                "label": 1,
            }
        )
    return boxes


def build_detector_cache(split: str) -> None:
    """One `.nii.gz` per scan in `split`, plus a JSON of world-coordinate boxes.

    Train and val only, per `STEPS.md`. Resumable: a pair that already exists is skipped.
    """
    if split == "test":
        raise PermissionError(
            "the test split is not cached; step 06 caches train and val only"
        )

    from lungscope.data.splits import load_split
    from lungscope.io.load import load_scan

    import pandas as pd

    from lungscope.settings import get_settings

    config = get_config()
    out_dir = config.cache_dir("detector")
    out_dir.mkdir(parents=True, exist_ok=True)

    patients = set(load_split(split)["patient_id"].astype(str))
    manifest = pd.read_parquet(get_settings().manifests_dir / "scans.parquet")
    scans = manifest[manifest["patient_id"].astype(str).isin(patients)]
    table = load_nodules()

    written = skipped = failed = 0
    for series_uid, group in sorted(scans.groupby("series_uid")):
        nii = out_dir / f"{series_uid}.nii.gz"
        boxes_path = out_dir / f"{series_uid}.boxes.json"
        if nii.is_file() and boxes_path.is_file():
            skipped += 1
            continue
        try:
            scan = load_scan(Path(str(group.iloc[0]["path"])))
            array, affine = _ras_geometry(scan, config.bundle_spacing_xyz)
            # The write reorients the voxels into RAS array order, so the affine it returns is
            # the one describing the file on disk. Boxes must be computed against *that*; using
            # the pre-reorientation affine would transpose every box.
            stored_affine = _write_nifti(nii, array, affine)
            boxes = boxes_for_series(table, str(series_uid), stored_affine)
            boxes_path.write_text(
                json.dumps(
                    {
                        "series_uid": str(series_uid),
                        "patient_id": str(group.iloc[0]["patient_id"]),
                        "split": split,
                        "spacing_xyz": list(config.bundle_spacing_xyz),
                        "axcodes": config.bundle_axcodes,
                        "box_mode": config.box_mode,
                        "window": list(config.bundle_window),
                        # Shape *as stored*, in (x, y, z) order, so a reader can bound-check
                        # boxes without opening the volume.
                        "shape_xyz": [
                            int(v) for v in np.asarray(array.shape, dtype=int)[::-1]
                        ],
                        "boxes": boxes,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            written += 1
        except Exception as exc:  # noqa: BLE001 - one bad scan must not stop the run
            print(f"  {series_uid}: {type(exc).__name__}: {exc}", flush=True)
            failed += 1
        if written % 25 == 0 and written:
            print(f"  {written} written, {skipped} skipped, {failed} failed", flush=True)

    print(
        f"detector cache ({split}): {written} written, {skipped} already present, "
        f"{failed} failed -> {out_dir}"
    )


def _write_nifti(
    path: Path, array_zyx: np.ndarray, affine_zyx_to_ras_xyz: np.ndarray
) -> np.ndarray:
    """Write ``(Z, Y, X)`` HU as a NIfTI stored in **RAS** array order; return its affine.

    Handing nibabel a ``(Z, Y, X)`` array with a ``(z, y, x)``-indexed affine is geometrically
    correct -- nibabel treats array axis 0 as the affine's first column -- but it stores the
    voxels with axes ``(S, P, L)``. The bundle's preprocessing begins with
    ``Orientationd(axcodes="RAS")``, which would then have to permute every volume at load time.
    `STEPS.md` asks for the bundle's spacing *and orientation*, so the voxels are reordered here
    once, with nibabel's own routine rather than a hand-written transpose.

    Returns the affine of the *written* image, which is what a caller needs in order to place
    boxes: after reorientation the old affine no longer describes the stored array.
    """
    import nibabel as nib

    image = nib.Nifti1Image(np.asarray(array_zyx, dtype=np.int16), affine_zyx_to_ras_xyz)
    image.set_data_dtype(np.int16)
    canonical = nib.as_closest_canonical(image)
    nib.save(canonical, str(path))
    return np.asarray(canonical.affine, dtype=np.float64)
