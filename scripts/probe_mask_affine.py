"""Does the step 04 mask npz hold a usable affine?

`_save_mask` writes both `affine` and `direction`/`origin_xyz`/`spacing_xyz`. If they agree, the
affine is the (z, y, x) -> (x, y, z) mm matrix and `Scan(affine=...)` is unnecessary. If they do
not agree, one of the two is wrong and the cache builder must not use it.
"""

from __future__ import annotations

import sys

import numpy as np


def main() -> int:
    import pandas as pd

    from lungscope.settings import get_settings

    settings = get_settings()
    table = pd.read_parquet(settings.repo_root / "data" / "nodules.parquet")
    for row in table.head(3).itertuples():
        with np.load(str(row.mask_path)) as payload:
            affine = np.asarray(payload["affine"], dtype=np.float64)
            direction = np.asarray(payload["direction"], dtype=np.float64)
            origin = np.asarray(payload["origin_xyz"], dtype=np.float64)
            spacing = np.asarray(payload["spacing_xyz"], dtype=np.float64)
            mask = np.asarray(payload["mask"])

        # The documented construction: direction @ diag(spacing_xyz) @ FLIP.
        flip = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
        rebuilt = direction @ np.diag(spacing) @ flip

        print(f"\n{row.nodule_uid}")
        print(f"  mask shape {mask.shape}, nonzero {int((mask > 0).sum())}")
        print(f"  affine stored:\n{np.round(affine[:3], 4)}")
        print(f"  rebuilt from direction/origin/spacing:\n{np.round(rebuilt, 4)}")
        print(f"  agree on linear part: {np.allclose(affine[:3, :3], rebuilt, atol=1e-6)}")
        print(f"  origin (stored)      : {np.round(origin, 3)}")
        print(f"  origin (affine col 3): {np.round(affine[:3, 3], 3)}")
        print(f"  agree on origin      : {np.allclose(origin, affine[:3, 3], atol=1e-6)}")
        print(f"  det(affine linear)   : {np.linalg.det(affine[:3, :3]):.4f}")
        print(f"  spacing              : {spacing}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
