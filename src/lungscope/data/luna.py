"""LUNA16 annotations: the independent check on our LIDC masks.

LUNA16's ``annotations.csv`` gives one row per nodule as ``seriesuid, coordX, coordY, coordZ,
diameter_mm``. Those centres were produced by a different group with a different tool from the
same LIDC scans, which is exactly why the step 04 gate matches them against our consensus masks:
agreement cannot come from our own code being self-consistently wrong.

Two details that matter:

* the coordinates are **world millimetres** in the same LPS frame as this project's
  :class:`~lungscope.io.geometry.Scan` origins, so they compare directly once converted to
  voxel indices with :func:`lungscope.data.lidc.luna_center_in_scan`. They are not voxel indices;
  treating them as such puts every candidate in the wrong place and still "works".
* ``diameter_mm`` is the diameter of the enclosing sphere, so it is systematically **larger**
  than the equivalent-sphere diameter computed from a consensus mask. The gate therefore
  compares with a tolerance rather than expecting equality.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

#: Column names LUNA16 ships, in file order, with the names used here.
COLUMNS = {
    "seriesuid": "series_uid",
    "coordX": "coord_x",
    "coordY": "coord_y",
    "coordZ": "coord_z",
    "diameter_mm": "diameter_mm",
}


def load_luna_annotations(path) -> "object":
    """Read ``annotations.csv`` into a DataFrame with ``series_uid`` and ``center_xyz_mm``.

    The three coordinate columns are kept individually as well as combined, because a caller
    that only needs the centre vector should not have to rebuild it, and one that joins on the
    series UID needs the plain column.

    Raises ``FileNotFoundError`` rather than returning an empty frame: an empty annotation set
    would make the gate's match rate 0/0 and pass vacuously.
    """
    import pandas as pd  # noqa: PLC0415

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no LUNA16 annotations at {path}")

    frame = pd.read_csv(path)
    missing = set(COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")

    frame = frame.rename(columns=COLUMNS)
    # Numeric, and NaN is refused rather than coerced to 0: a row with a blank coordinate is a
    # malformed line, and a nodule at the origin would silently never match a mask.
    for column in ("coord_x", "coord_y", "coord_z", "diameter_mm"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    bad = frame[["coord_x", "coord_y", "coord_z", "diameter_mm"]].isna().any(axis=1)
    if bad.any():
        raise ValueError(f"{path.name} has {int(bad.sum())} row(s) with no numeric coordinate")

    frame["center_xyz_mm"] = list(
        zip(frame["coord_x"], frame["coord_y"], frame["coord_z"], strict=True)
    )
    frame["series_uid"] = frame["series_uid"].astype(str)
    return frame.reset_index(drop=True)


def centers_as_array(frame, series_uid: str | None = None) -> np.ndarray:
    """The centres as an ``(N, 3)`` float array in millimetres, optionally one series."""
    subset = frame if series_uid is None else frame[frame["series_uid"] == series_uid]
    return np.asarray(
        [tuple(value) for value in subset["center_xyz_mm"]], dtype=np.float64
    ).reshape(-1, 3)


def index_by_series(frame) -> dict[str, "object"]:
    """``series_uid -> rows``, built once so a loop over scans is not a scan of the table."""
    return {
        str(uid): group.reset_index(drop=True)
        for uid, group in frame.groupby("series_uid", sort=False)
    }


# ------------------------------------------------------------------------ matching


def match_centres_to_masks(centres_xyz_mm, mask_paths, tolerance_mm: float = 3.0):
    """Match LUNA16 centres to our masks, returning the index of the best match or ``None``.

    "Inside, or within ``tolerance_mm``" is computed as the distance from the centre to the
    nearest **voxel of the mask**, so a centre inside a lesion has distance ~0 and one just
    outside it has its true gap. Using only surface voxels would be wrong: the centre of a
    22 mm nodule is 11 mm from its own surface, so a surface-only test would reject a centre
    that is squarely inside the lesion. (That mistake scored 3% here before it was fixed.)

    Building one tree over **all** masks of a series, with a label per voxel, turns the whole
    series into a single query rather than one per nodule.

    Returns ``(matched_index_or_None, distance_mm)``.
    """
    from scipy.spatial import cKDTree  # noqa: PLC0415

    if not mask_paths:
        return None, float("inf")

    points = []
    labels = []
    for index, path in enumerate(mask_paths):
        with np.load(str(path)) as payload:
            mask = payload["mask"]
            affine = payload["affine"]
        voxels = np.argwhere(mask > 0)
        if not len(voxels):
            continue
        # Voxel index (z, y, x) -> world mm through the stored affine, in the same order.
        homogeneous = np.column_stack([voxels, np.ones(len(voxels))])
        points.append((affine @ homogeneous.T).T[:, :3])
        labels.append(np.full(len(voxels), index, dtype=np.int32))

    if not points:
        return None, float("inf")

    tree = cKDTree(np.vstack(points))
    distance, nearest = tree.query(np.asarray(centres_xyz_mm, dtype=np.float64).reshape(3))
    if distance > tolerance_mm:
        return None, float(distance)
    return int(np.concatenate(labels)[nearest]), float(distance)


def match_many(centres_xyz_mm, mask_paths, tolerance_mm: float = 3.0):
    """Vectorised form of :func:`match_centres_to_masks` for many centres at once.

    One tree per series, one query for all of that series' centres. Returns
    ``(indices, distances)`` where an index of ``-1`` means "no match".
    """
    from scipy.spatial import cKDTree  # noqa: PLC0415

    centres = np.asarray(centres_xyz_mm, dtype=np.float64).reshape(-1, 3)
    if not len(centres) or not mask_paths:
        return np.full(len(centres), -1, dtype=np.int64), np.full(
            len(centres), np.inf, dtype=np.float64
        )

    points = []
    labels = []
    for index, path in enumerate(mask_paths):
        with np.load(str(path)) as payload:
            mask = payload["mask"]
            affine = payload["affine"]
        voxels = np.argwhere(mask > 0)
        if not len(voxels):
            continue
        homogeneous = np.column_stack([voxels, np.ones(len(voxels))])
        points.append((affine @ homogeneous.T).T[:, :3])
        labels.append(np.full(len(voxels), index, dtype=np.int64))

    if not points:
        return np.full(len(centres), -1, dtype=np.int64), np.full(
            len(centres), np.inf, dtype=np.float64
        )

    tree = cKDTree(np.vstack(points))
    distances, nearest = tree.query(centres)
    label_array = np.concatenate(labels)
    indices = label_array[nearest]
    indices = np.where(distances <= tolerance_mm, indices, -1)
    return indices.astype(np.int64), np.asarray(distances, dtype=np.float64)
