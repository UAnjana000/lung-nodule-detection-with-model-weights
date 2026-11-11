"""Confirm the cache used one mask per series instead of per nodule.

`build_cache` loads `mask_path` from `group.iloc[0]` -- the first row of the series group -- and
then crops that single mask for every nodule in the series. If any series holds more than one
nodule with a different mask file, every nodule after the first was cropped from the wrong mask,
which would make the cube empty wherever the two lesions do not overlap.
"""

from __future__ import annotations

import sys


def main() -> int:
    import pandas as pd

    from lungscope.settings import get_settings

    settings = get_settings()
    table = pd.read_parquet(settings.repo_root / "data" / "nodules.parquet")

    per_series = table.groupby("series_uid").size()
    multi = per_series[per_series > 1]
    print(f"series with nodules      : {len(per_series):,}")
    print(f"series with >1 nodule    : {len(multi):,}")
    print(f"nodules in those series  : {int(multi.sum()):,} of {len(table):,}")

    # Do the nodules of one series have distinct mask files?
    differing = 0
    for _uid, group in table.groupby("series_uid"):
        if len(group) > 1 and group["mask_path"].nunique() > 1:
            differing += 1
    print(f"those with distinct masks: {differing:,}")

    if differing:
        sample = table[table["series_uid"].isin(
            [uid for uid, g in table.groupby("series_uid") if len(g) > 1]
        )].groupby("series_uid").head(3)
        print("\nexample rows:")
        print(
            sample[["series_uid", "nodule_uid", "mask_path"]]
            .head(6)
            .to_string(index=False)
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
