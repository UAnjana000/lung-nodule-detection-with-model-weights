"""Measure LUNA16 agreement on a subset, fast enough to iterate on (probe).

The step 04 gate needs ~45 minutes because it loads every mask once per series. When iterating on
the matcher or the rasterizer, that is too slow to learn from: this runs the same comparison on
``--limit`` series and prints the match rate and the diameter difference, so a wrong tolerance or
a transposed mask shows up in minutes.

It deliberately reuses the library's own :func:`lungscope.data.luna.match_many`, so it measures
the gate's code path and not a second implementation of it.

    python scripts/probe_luna_agreement.py --limit 15
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=15, help="series to check")
    parser.add_argument("--tolerance-mm", type=float, default=3.0)
    parser.add_argument("--table", type=Path, default=None)
    args = parser.parse_args(argv)

    import numpy as np
    import pandas as pd

    from lungscope.data.build_nodules import load_nodules
    from lungscope.data.luna import load_luna_annotations, match_many
    from lungscope.settings import get_settings

    settings = get_settings()
    table_path = args.table or (settings.repo_root / "data" / "nodules.parquet")
    nodules = load_nodules(table_path)
    luna = load_luna_annotations(settings.raw_dir / "luna16" / "annotations.csv")

    strong = nodules[nodules["n_readers"] >= 3]
    masks: dict[str, list] = {}
    diameters: dict[str, list] = {}
    for row in strong.itertuples():
        masks.setdefault(str(row.series_uid), []).append(row.mask_path)
        diameters.setdefault(str(row.series_uid), []).append(row.diameter_mm)

    series = [uid for uid in masks if uid in set(luna["series_uid"])][: args.limit]
    print(f"table   : {len(nodules):,} nodules, {strong.shape[0]:,} with >= 3 readers")
    print(f"checking: {len(series)} series, tolerance {args.tolerance_mm} mm")
    print()
    print(f"{'series':30} {'luna':>5} {'ours':>5} {'matched':>8} {'median d mm':>12}")
    print("-" * 70)

    total_matched = total_checked = 0
    all_differences: list[float] = []
    for uid in series:
        group = luna[luna["series_uid"] == uid]
        centres = [tuple(value) for value in group["center_xyz_mm"]]
        indices, _distances = match_many(centres, masks[uid], args.tolerance_mm)
        hits = int((indices >= 0).sum())
        differences = [
            float(diameter) - float(diameters[uid][index])
            for index, diameter in zip(indices, group["diameter_mm"], strict=True)
            if index >= 0
        ]
        total_checked += len(centres)
        total_matched += hits
        all_differences.extend(differences)
        median = f"{np.median(differences):+.2f}" if differences else "-"
        print(f"{uid[:30]:30} {len(centres):>5} {len(masks[uid]):>5} {hits:>8} {median:>12}")

    print()
    if total_checked:
        print(
            f"overall match rate: {total_matched}/{total_checked} = "
            f"{100 * total_matched / total_checked:.1f}%"
        )
    if all_differences:
        absolute = np.abs(np.asarray(all_differences))
        print(
            f"diameter difference: median |d| = {np.median(absolute):.2f} mm, "
            f"median signed = {np.median(all_differences):+.2f} mm"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
