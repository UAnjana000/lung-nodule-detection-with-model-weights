"""Find out whether pylidc can build masks on this numpy, and what else can rasterize.

`pylidc.Annotation.bbox()` raised ``AttributeError: module 'numpy' has no attribute 'int'``
under numpy 2.x. That is not a detail to work around blindly: it decides whether step 04 uses
pylidc at all, or reads the same tables directly and rasterizes with its own code.

This probe answers four questions and changes nothing:

1. which numpy, pylidc and pandas are installed;
2. how often ``np.int`` (and other removed aliases) appear in pylidc's source, and where;
3. which rasterizer is available (``skimage.draw``, ``PIL.ImageDraw``, ``scipy``);
4. whether the tables hold everything a mask needs without calling pylidc at all -- every
   contour's ``coords``, ``image_k_position`` and the scan's sorted slice list.

    python scripts/probe_pylidc_masks.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

REMOVED_ALIASES = ("np.int", "np.float", "np.bool", "np.object")


def main() -> int:
    import numpy as np
    import pylidc as pl

    print(f"numpy    : {np.__version__}")
    print(f"pillow   : {_version('PIL')}")
    print(f"skimage  : {_version('skimage')}")
    print(f"scipy    : {_version('scipy')}")
    print(f"pyarrow  : {_version('pyarrow')}")
    print(f"pylidc   : {pl.__file__}")
    print()

    print("== removed numpy aliases inside pylidc ==")
    root = Path(pl.__file__).parent
    hits = 0
    for path in sorted(root.rglob("*.py")):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for alias in REMOVED_ALIASES:
                if re.search(rf"\b{re.escape(alias)}\b(?!\d)", line):
                    print(f"  {path.name}:{number}: {line.strip()[:110]}")
                    hits += 1
                    break
    print(f"  total: {hits} line(s)\n")

    print("== what rasterization is available ==")
    try:
        from skimage.draw import polygon  # noqa: PLC0415

        rows = np.array([1, 1, 3], dtype=float)
        cols = np.array([1, 3, 1], dtype=float)
        rr, cc = polygon(rows, cols, shape=(5, 5))
        print(f"  skimage.draw.polygon works: {len(rr)} pixel(s) filled")
    except Exception as exc:  # noqa: BLE001
        print(f"  skimage.draw.polygon unavailable: {type(exc).__name__}: {exc}")
    try:
        from PIL import Image, ImageDraw  # noqa: PLC0415

        canvas = Image.new("L", (5, 5), 0)
        ImageDraw.Draw(canvas).polygon([(1, 1), (3, 1), (1, 3)], fill=1)
        print(f"  PIL.ImageDraw works: {int(np.asarray(canvas).sum())} pixel(s) filled")
    except Exception as exc:  # noqa: BLE001
        print(f"  PIL.ImageDraw unavailable: {type(exc).__name__}: {exc}")
    print()

    print("== do the tables alone carry what a mask needs? ==")
    scan = pl.query(pl.Scan).filter(pl.Scan.patient_id == "LIDC-IDRI-0078").first()
    if scan is None:
        print("  no scan for LIDC-IDRI-0078")
        return 1
    names = [n.strip() for n in scan.sorted_dicom_file_names.split(",")]
    print(f"  scan {scan.id}: {len(names)} slices in sorted_dicom_file_names")
    print(f"  zvals rows available: {len(scan.zvals)}")
    annotation = scan.annotations[0]
    print(f"  annotation {annotation.id}: {len(annotation.contours)} contour(s)")
    for contour in annotation.contours[:2]:
        print(
            f"    contour {contour.id}: file={contour.dicom_file_name} "
            f"z={contour.image_z_position} k={contour.image_k_position} "
            f"inclusion={contour.inclusion} coords_len={len(contour.coords)}"
        )
        print(f"      coords head: {contour.coords[:60]!r}")
        print(
            f"      file index in sorted list: "
            f"{names.index(contour.dicom_file_name) if contour.dicom_file_name in names else 'MISSING'}"
        )

    print()
    print("== how many annotations are ragged (some contours excluded)? ==")
    ragged = 0
    for ann in scan.annotations:
        flags = {bool(c.inclusion) for c in ann.contours}
        if len(flags) > 1:
            ragged += 1
    print(f"  on this scan: {ragged} of {len(scan.annotations)}")
    return 0


def _version(module: str) -> str:
    try:
        return getattr(__import__(module), "__version__", "present")
    except Exception as exc:  # noqa: BLE001
        return f"missing ({type(exc).__name__})"


if __name__ == "__main__":
    sys.exit(main())
