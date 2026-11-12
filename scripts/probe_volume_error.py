"""What is the actual distribution of cached-mask volume error?

Two thresholds were guessed and both were wrong, which means the distribution was never measured.
This prints it so the honest bound follows from the data instead of from trial and error.
"""

from __future__ import annotations

import sys

import numpy as np


def main() -> int:
    import pandas as pd

    from lungscope.config import get_config
    from lungscope.preprocess.pipeline import load_mask_geometry, load_nodule_cache
    from lungscope.settings import get_settings

    settings = get_settings()
    table = pd.read_parquet(settings.repo_root / "data" / "nodules.parquet")
    rows = table.set_index(table["nodule_uid"].astype(str))
    directory = get_config().cache_dir("nodule")

    records = []
    for path in sorted(directory.glob("*.npz")):
        uid = path.stem
        if uid not in rows.index:
            continue
        payload = load_nodule_cache(uid)
        mask = np.asarray(payload["mask"]).astype(bool)
        reference = float(payload["source_volume_mm3"])
        if reference <= 0:
            continue
        spacing = np.asarray(payload["spacing_xyz"], dtype=np.float64)
        cached = float(mask.sum()) * float(np.prod(spacing))

        thin = 0.0
        try:
            geometry = load_mask_geometry(str(rows.loc[uid, "mask_path"]))
            source = geometry["mask"] > 0
            if source.any():
                zyx = np.argwhere(source)
                extent = (zyx.max(axis=0) - zyx.min(axis=0) + 1) * np.asarray(
                    geometry["spacing_xyz"]
                )[::-1]
                thin = float(extent.min())
        except (FileNotFoundError, KeyError):
            pass

        records.append(
            {
                "nodule_uid": uid,
                "thin_mm": thin,
                "volume_mm3": reference,
                "cache_mm3": cached,
                "abs_err": abs(cached - reference),
                "rel_err": abs(cached - reference) / reference,
            }
        )

    frame = pd.DataFrame(records)
    print(f"nodules compared: {len(frame):,}")
    for name in ("rel_err", "abs_err"):
        series = frame[name]
        print(
            f"{name:<8} median {series.median():>7.3f}  p90 {series.quantile(0.90):>7.3f}  "
            f"p99 {series.quantile(0.99):>7.3f}  p99.9 {series.quantile(0.999):>7.3f}  "
            f"max {series.max():>7.3f}"
        )

    for bound in (0.10, 0.12, 0.15, 0.20):
        print(f"  relative > {bound:.0%}: {int((frame['rel_err'] > bound).sum())} nodules")
    for slack in (3.0, 5.0, 8.0, 12.0):
        allowed = 0.10 * frame["volume_mm3"] + slack
        print(f"  10% + {slack:>4.1f} mm3 floor: {int((frame['abs_err'] > allowed).sum())} failures")

    print("\nworst 10 by relative error:")
    print(
        frame.sort_values("rel_err", ascending=False)
        .head(10)[["nodule_uid", "thin_mm", "volume_mm3", "cache_mm3", "abs_err"]]
        .to_string(index=False)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
