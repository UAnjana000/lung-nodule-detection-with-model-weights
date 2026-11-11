"""Check the detector cache volume's NIfTI orientation and array order.

`nibabel` treats array axis 0 as the affine's first column. Our arrays are `(Z, Y, X)`, so
writing one straight to a NIfTI mislabels the volume: what nibabel calls the first axis is the
patient's head-foot, and what it calls the third is left-right. `Orientationd(axcodes="RAS")` in
the bundle means the array must actually *be* ordered (right-left, anterior-posterior,
superior-inferior), not merely carry a correct-looking affine.

This prints what the cache actually wrote, so the fix is measured rather than assumed.
"""

from __future__ import annotations

import sys


def main() -> int:
    import nibabel as nib
    import numpy as np

    from lungscope.config import get_config

    directory = get_config().cache_dir("detector")
    volumes = sorted(directory.glob("*.nii.gz"))
    if not volumes:
        print("the detector cache is empty")
        return 1

    print(f"{len(volumes):,} volumes")
    for path in volumes[:3]:
        image = nib.load(str(path))
        affine = np.asarray(image.affine, dtype=np.float64)
        shape = image.shape
        print(f"\n{path.name}")
        print(f"  shape          : {shape}")
        print(f"  axcodes        : {nib.aff2axcodes(affine)}")
        print(f"  zooms          : {np.round(image.header.get_zooms()[:3], 4)}")
        print(f"  affine\n{np.round(affine[:3], 4)}")
        data = np.asanyarray(dataobj, dtype=np.int16)
        print(f"  dtype {data.dtype}, min {int(data.min())}, max {int(data.max())}")
        # A lung is air: the big low-value region. Its extent tells us the voxels are really
        # ordered (x, y, z) = (left-right, front-back, head-foot).
        mean_per_axis = [float(data.mean(axis=axis)) for axis in (0, 1, 2)]
        print(f"  mean HU along each axis: {[round(v, 1) for v in mean_per_axis]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
