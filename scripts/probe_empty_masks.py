"""Are the empty cached masks a cache bug, or genuinely empty consensus masks?

A 50 % consensus mask can legitimately be empty: if three readers each drew a disjoint contour,
no voxel is inside all of them. Such a nodule cannot train a segmenter, so the honest thing is to
exclude it at build time and say how many -- not to keep a cube of zeros that a Dice loss would
score as a perfect negative.

This counts, over the real table: source masks that are empty, cached cubes that are empty, and
whether the two sets are the same nodules.
"""

from __future__ import annotations

import sys

import numpy as np


def main() -> int:
    import pandas as pd

    from lungscope.config import get_config
    from lungscope.preprocess.pipeline import load_mask_npz, nodule_cache_path
    from lungscope.settings import get_settings

    settings = get_settings()
    table = pd.read_parquet(settings.repo_root / "data" / "nodules.parquet")

    empty_source, empty_cache, missing_source, both = set(), set(), 0, set()
    checked = 0
    for row in table.itertuples():
        uid = str(row.nodule_uid)
        mask_path = str(row.mask_path)
        try:
            mask, _affine, _spacing = load_mask_npz(mask_path)
        except FileNotFoundError:
            missing_source += 1
            continue
        checked += 1
        source_empty = not bool(mask.any())
        cache_path = nodule_cache_path(uid)
        if not cache_path.is_file():
            if source_empty:
                empty_source.add(uid)
            continue
        with np.load(cache_path) as payload:
            cached_empty = not bool(np.asarray(payload["mask"]).any())
        if source_empty:
            empty_source.add(uid)
        if cached_empty:
            empty_cache.add(uid)
        if source_empty and cached_empty:
            both.add(uid)

    print(f"nodules in the table        : {len(table):,}")
    print(f"source masks read           : {checked:,}")
    print(f"mask files missing          : {missing_source:,}")
    print(f"genuinely empty source masks: {len(empty_source):,}")
    print(f"empty cached cubes          : {len(empty_cache):,}")
    print(f"empty in both (agreement)   : {len(both):,}")
    stray = empty_cache - empty_source
    print(f"cached empty but source not : {len(stray):,}")
    if stray:
        print(f"  examples: {sorted(stray)[:5]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
