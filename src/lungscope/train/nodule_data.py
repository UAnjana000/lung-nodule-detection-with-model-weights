"""Split-checked nodule records with on-demand loading for training."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from lungscope.augment.online import derive_seed, get_train_transforms, transform_plan
from lungscope.eval.seg_metrics import center_crop, window_unit


def experimental_membership(directory: Path):
    """Allow transfers from frozen validation while keeping all patient boundaries explicit."""
    import pandas as pd

    from lungscope.data.splits import load_split

    original = {name: set(load_split(name).patient_id.astype(str)) for name in ("train", "val")}
    frames = {name: pd.read_csv(directory / f"{name}.csv") for name in ("train", "val")}
    members = {name: set(frame.patient_id.astype(str)) for name, frame in frames.items()}
    if (any(len(members[name]) != len(frame) for name, frame in frames.items())
        or not original["train"] <= members["train"] or not members["val"] <= original["val"]
        or members["train"] & members["val"]
        or members["train"] | members["val"] != original["train"] | original["val"]):
        raise ValueError("experimental nodule split must move whole patients from frozen validation to train")
    return members


def nodule_records(split: str, *, offline: bool = False, split_directory: Path | None = None) -> list[dict]:
    from lungscope.augment import get_augment_config
    from lungscope.augment.offline import read_index
    from lungscope.data.splits import load_split
    from lungscope.preprocess.pipeline import load_nodules, nodule_cache_path

    if split not in {"train", "val"} or (offline and (split != "train" or split_directory is not None)):
        raise ValueError("offline nodules are available only to the training split")
    patients = (experimental_membership(split_directory)[split] if split_directory is not None
                else set(load_split(split)["patient_id"].astype(str)))
    table = load_nodules()
    selected = table[table["patient_id"].astype(str).isin(patients)]
    originals = {}
    for row in selected.sort_values("nodule_uid").itertuples():
        uid = str(row.nodule_uid)
        if uid in originals:
            raise ValueError(f"duplicate nodule {uid}")
        if nodule_cache_path(uid).is_file():
            originals[uid] = {
                "uid": uid, "source_uid": uid, "patient": str(row.patient_id), "offline": False,
                "cache_bytes": nodule_cache_path(uid).stat().st_size,
                "solidity": str(row.solidity), "calcification": str(row.calcification),
            }
    if not originals:
        raise RuntimeError(f"no readable cached nodules for {split}")
    records = list(originals.values())
    print(f"NODULE_COVERAGE {split} retained={len(records)} expected={len(selected)}", flush=True)
    if offline:
        root = get_augment_config().augmented_dir("mix")
        index = read_index("mix")
        if index.empty or not index["sample_uid"].is_unique:
            raise ValueError("offline augmentation index is empty or contains duplicate samples")
        empty_masks = 0
        for row in index.sort_values("sample_uid").itertuples():
            source = originals.get(str(row.nodule_uid))
            uid = str(row.sample_uid)
            if (
                str(row.split) != "train" or source is None or str(row.patient_id) != source["patient"]
                or not (root / uid).is_dir()
            ):
                raise ValueError(f"invalid offline training record {uid}")
            diameter = float(row.augmented_diameter_mm)
            if not np.isfinite(diameter) or diameter < 0:
                raise ValueError(f"invalid offline training diameter for {uid}")
            # Step 08 records a zero equivalent diameter exactly when no mask voxels survive.
            if diameter == 0:
                empty_masks += 1
                continue
            records.append({**source, "uid": uid, "offline": True})
        if empty_masks == len(index):
            raise ValueError("no offline masks survived augmentation")
        print(f"OFFLINE_COVERAGE train retained={len(index) - empty_masks} empty_mask={empty_masks} "
              f"indexed={len(index)}", flush=True)
    return records


def load_nodule_record(record: dict) -> dict:
    from lungscope.augment import get_augment_config
    from lungscope.augment.offline import load_augmented
    from lungscope.io.geometry import voxel_to_world
    from lungscope.preprocess.pipeline import load_nodule_cache

    if not record["offline"]:
        return {**load_nodule_cache(record["uid"]), **record}
    roi, mask, labels = load_augmented(get_augment_config().augmented_dir("mix") / record["uid"])
    if (
        not mask.any() or labels.get("split") != "train" or labels.get("patient_id") != record["patient"]
        or labels.get("nodule_uid") != record["source_uid"]
    ):
        raise ValueError(f"invalid offline nodule payload: {record['uid']}")
    points = np.argwhere(mask)
    centre = np.rint((points.min(0) + points.max(0)) / 2).astype(int)
    start = centre - np.array(mask.shape) // 2
    if not np.allclose(roi.spacing_xyz, 1.0):
        raise ValueError(f"expected a 1 mm augmented crop: {record['uid']}")
    # Keep the transformed lesion centred in the context cube for the same jitter range.
    from scipy.ndimage import shift

    return {
        **record,
        "image": shift(roi.array, -start, order=0, mode="constant", cval=-1024, prefilter=False),
        "mask": shift(mask, -start, order=0, mode="constant", cval=0, prefilter=False),
        "spacing_xyz": roi.spacing_xyz,
        "origin_xyz": voxel_to_world(roi, start),
    }


class OnlineNoduleTransform:
    def __init__(self, task: str, recipe: str, seed: int, *, translation_max_vox: float | None = None):
        from lungscope.augment import get_augment_config

        self.plan = transform_plan(task, recipe)
        self.configuration = get_augment_config().raw if self.plan else None
        self.transform = get_train_transforms(task, recipe, translation_max_vox=translation_max_vox)
        self.seed = seed

    def __call__(self, image, mask, epoch: int, draw: int, *, keep_mask_values: bool = False):
        if not self.plan:
            return np.asarray(image), np.asarray(mask)
        # zero padding in the transforms must represent air in HU space.
        self.transform.set_random_state(seed=derive_seed(self.seed, "online", epoch, draw) % (2**32))
        pair = self.transform({
            "image": np.asarray(image, dtype=np.float32)[None] + 1024.0,
            "mask": np.asarray(mask, dtype=np.float32)[None],
        })
        values = np.asarray(pair["mask"])[0]
        return np.asarray(pair["image"])[0] - 1024.0, values if keep_mask_values else values != 0


def classifier_input(image: np.ndarray, windows, size: int = 64) -> np.ndarray:
    crop = center_crop(image, size)
    return np.stack([window_unit(crop, *window) for window in windows])
