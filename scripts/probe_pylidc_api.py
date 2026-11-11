"""Print the pylidc API surface and one contour's shape (step 04 probe).

Step 04 has to build masks from pylidc contours. Rather than trust memory about the API, this
reads it from the installed package: the public members of the three classes, what a contour's
``to_matrix()`` returns, and what ``annotation.bbox()`` / ``centroid()`` return. The reader is
written against what this prints.

    python scripts/probe_pylidc_api.py [--patient LIDC-IDRI-0078]
"""

from __future__ import annotations

import argparse
import sys


def _public(cls) -> list[str]:
    return [name for name in dir(cls) if not name.startswith("_")]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--patient",
        default="LIDC-IDRI-0078",
        help="patient to open for the worked example",
    )
    args = parser.parse_args(argv)

    import numpy as np  # noqa: PLC0415
    import pylidc as pl  # noqa: PLC0415

    print(f"pylidc: {pl.__file__}")
    print()
    for name in ("Scan", "Annotation", "Contour"):
        print(f"{name}: {_public(getattr(pl, name))}")

    print()
    print("== worked example ==")
    scan = pl.query(pl.Scan).filter(pl.Scan.patient_id == args.patient).first()
    if scan is None:
        print(f"no scan for {args.patient}")
        return 1
    print(f"scan: patient_id={scan.patient_id} series_uid={scan.series_instance_uid}")
    print(f"  slice_thickness={scan.slice_thickness} pixel_spacing={scan.pixel_spacing}")
    print(f"  contrast_used={scan.contrast_used} is_from_initial={scan.is_from_initial}")
    print(f"  to_volume shape={scan.to_volume().shape}")

    annotations = scan.annotations
    print(f"  annotations: {len(annotations)}")
    for ann in annotations:
        print(
            f"    nodule_id={ann._nodule_id} n_contours={len(ann.contours)} "
            f"texture={ann.texture} calcification={ann.calcification} "
            f"subtlety={ann.subtlety} malignancy={ann.malignancy}"
        )
        print(f"      bbox={ann.bbox()}")
        print(f"      centroid={ann.centroid()}")
        print(f"      diameter={getattr(ann, 'diameter', 'n/a')}")
        contour = ann.contours[0]
        matrix = np.asarray(contour.to_matrix())
        print(f"      contour id={contour.id} image_z={contour.image_z_position}")
        print(f"      inclusion={contour.inclusion} dcm={contour.dicom_file_name}")
        print(f"      to_matrix: shape={matrix.shape} dtype={matrix.dtype}")
        print(f"      first rows: {matrix[:3].tolist()}")

    print()
    print("== counts across the database ==")
    scans = pl.query(pl.Scan).all()
    print(f"scans: {len(scans)}")
    print(f"  with >=1 annotation: {sum(1 for s in scans if len(s.annotations))}")
    print(f"  distinct patients: {len({s.patient_id for s in scans})}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
