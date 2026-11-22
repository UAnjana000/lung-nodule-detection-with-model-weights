"""Build the synthetic phantom CT the step 02 gate checks against.

The phantom is fully specified, so geometry and resampling bugs show up as a wrong
HU value or a wrong millimetre position rather than as "the image looks fine".

Specification (``STEPS.md`` step 02):

* ``160 x 256 x 256`` voxels, spacing ``(x, y, z) = (0.7, 0.7, 1.25)`` mm;
* a non-zero origin, so an origin bug cannot hide behind zeros;
* air-filled "lungs" at -850 HU inside a body at 40 HU;
* three spheres at known LPS centres: 8 mm solid (50 HU), 12 mm ground-glass
  (-600 HU), 6 mm calcified (400 HU).

It writes the same volume three ways: ``.mhd`` + ``.raw``, a DICOM series, and
``truth.json`` with centres, diameters, volumes and HU values.

Run on the workstation (no GPU, no torch)::

    python scripts/make_phantom.py --out data/fixtures/phantom
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# --- fixed geometry ---------------------------------------------------------
NX, NY, NZ = 256, 256, 160  # (x, y, z)
SPACING_XYZ = (0.7, 0.7, 1.25)
# Extent: x 178.5 mm, y 178.5 mm, z 198.75 mm. The origin centres the volume on the
# world origin and is deliberately non-zero and non-integer, so a hard-coded zero
# origin cannot pass the gate.
ORIGIN_XYZ = (-89.6, -89.6, -99.375)

BODY_HU = 40
LUNG_HU = -850
AIR_HU = -1000

# Body and lung ellipsoid half-axes, in millimetres, centred on the world origin.
# The z half-axis is kept clearly under the 99.4 mm volume half-extent, and the spheres
# below are placed inside it, so no sphere can be clipped by the volume edge.
BODY_RADII = (85.0, 85.0, 85.0)
LUNG_CENTERS_X = (-42.0, 42.0)
LUNG_RADII = (34.0, 45.0, 62.0)


@dataclass(frozen=True)
class Sphere:
    """One known lesion in the phantom, in LPS millimetres."""

    name: str
    center_xyz: tuple[float, float, float]
    diameter_mm: float
    hu: int

    @property
    def radius_mm(self) -> float:
        return self.diameter_mm / 2.0


# Centres chosen inside the lung fields. They are deliberately not on a voxel centre
# and not on integer millimetres, so rounding and origin bugs are visible.
SPHERES = (
    Sphere("solid_8mm", (-38.3, -20.7, -22.1), 8.0, 50),
    Sphere("ground_glass_12mm", (44.9, -12.4, 14.6), 12.0, -600),
    Sphere("calcified_6mm", (-30.1, 28.8, 12.3), 6.0, 400),
)


def voxel_grid_xyz() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """World ``(x, y, z)`` coordinate for every voxel, each shaped ``(Z, Y, X)``.

    Built with ``indexing="ij"`` over ``(z, y, x)`` so that the resulting arrays share
    the project's array order: index 0 is the slice axis.
    """
    x = ORIGIN_XYZ[0] + np.arange(NX, dtype=np.float64) * SPACING_XYZ[0]
    y = ORIGIN_XYZ[1] + np.arange(NY, dtype=np.float64) * SPACING_XYZ[1]
    z = ORIGIN_XYZ[2] + np.arange(NZ, dtype=np.float64) * SPACING_XYZ[2]
    gz, gy, gx = np.meshgrid(z, y, x, indexing="ij")  # each is (NZ, NY, NX)
    return gx, gy, gz


def build_array(spheres=SPHERES) -> np.ndarray:
    """The phantom volume as ``(Z, Y, X)`` ``int16`` HU."""
    gx, gy, gz = voxel_grid_xyz()
    array = np.full(gx.shape, AIR_HU, dtype=np.float64)

    # Body: an ellipsoid centred on the world origin.
    body = (
        (gx / BODY_RADII[0]) ** 2
        + (gy / BODY_RADII[1]) ** 2
        + (gz / BODY_RADII[2]) ** 2
    )
    array[body <= 1.0] = BODY_HU

    # Two lung fields, ellipsoids either side of the midline.
    for center_x in LUNG_CENTERS_X:
        lung = (
            ((gx - center_x) / LUNG_RADII[0]) ** 2
            + (gy / LUNG_RADII[1]) ** 2
            + (gz / LUNG_RADII[2]) ** 2
        )
        array[lung <= 1.0] = LUNG_HU

    # Spheres last, so they sit on top of the lung parenchyma.
    for sphere in spheres:
        distance = np.sqrt(
            (gx - sphere.center_xyz[0]) ** 2
            + (gy - sphere.center_xyz[1]) ** 2
            + (gz - sphere.center_xyz[2]) ** 2
        )
        array[distance <= sphere.radius_mm] = float(sphere.hu)

    return np.rint(array).astype(np.int16)


def build_truth(array: np.ndarray, spheres=SPHERES) -> dict:
    """Ground truth, including what was actually realised in the voxel grid."""
    gx, gy, gz = voxel_grid_xyz()
    truth: dict = {
        "grid": {
            "shape_zyx": [int(v) for v in array.shape],
            "spacing_xyz": list(SPACING_XYZ),
            "origin_xyz": list(ORIGIN_XYZ),
            "coordinate_system": "DICOM_LPS",
        },
        "body_hu": BODY_HU,
        "lung_hu": LUNG_HU,
        "spheres": [],
    }
    for sphere in spheres:
        # Count only voxels inside *this* sphere, so the spheres cannot mask each
        # other when two share an HU value.
        distance = np.sqrt(
            (gx - sphere.center_xyz[0]) ** 2
            + (gy - sphere.center_xyz[1]) ** 2
            + (gz - sphere.center_xyz[2]) ** 2
        )
        inside = (distance <= sphere.radius_mm) & (array == sphere.hu)
        voxels = int(inside.sum())
        truth["spheres"].append(
            {
                "name": sphere.name,
                "center_xyz_mm": list(sphere.center_xyz),
                "diameter_mm": sphere.diameter_mm,
                "radius_mm": sphere.radius_mm,
                "hu": sphere.hu,
                "nominal_volume_mm3": float(4.0 / 3.0 * np.pi * sphere.radius_mm**3),
                "voxel_count": voxels,
                "realised_volume_mm3": float(
                    voxels * SPACING_XYZ[0] * SPACING_XYZ[1] * SPACING_XYZ[2]
                ),
            }
        )
    return truth


def write_mhd(array: np.ndarray, path: Path) -> Path:
    """Write ``.mhd`` + ``.raw``. SimpleITK is used so the format is authoritative."""
    import SimpleITK as sitk

    image = sitk.GetImageFromArray(array)  # (Z, Y, X) -> sized (X, Y, Z)
    image.SetSpacing(SPACING_XYZ)
    image.SetOrigin(ORIGIN_XYZ)
    image.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
    path.parent.mkdir(parents=True, exist_ok=True)
    # `useCompression=False` writes a plain `.raw`, which is what LUNA16-style
    # consumers (and our own loader test) expect.
    sitk.WriteImage(image, str(path), False)
    return path


def write_dicom(array: np.ndarray, directory: Path) -> Path:
    """Write a DICOM series, one file per slice, with the same geometry as the .mhd."""
    import pydicom
    from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    directory.mkdir(parents=True, exist_ok=True)
    study_uid = generate_uid()
    series_uid = generate_uid()
    frame_uid = generate_uid()

    for index in range(array.shape[0]):
        slice_z = ORIGIN_XYZ[2] + index * SPACING_XYZ[2]
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = pydicom.uid.CTImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian

        dataset = FileDataset(
            str(directory / f"slice_{index:04d}.dcm"),
            {},
            file_meta=meta,
            preamble=b"\x00" * 128,
        )
        dataset.SOPClassUID = meta.MediaStorageSOPClassUID
        dataset.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
        dataset.StudyInstanceUID = study_uid
        dataset.SeriesInstanceUID = series_uid
        dataset.FrameOfReferenceUID = frame_uid
        dataset.Modality = "CT"
        dataset.PatientID = "LUNGSCOPE-PHANTOM"
        dataset.PatientName = "PHANTOM"
        dataset.Manufacturer = "LungScope"
        dataset.ManufacturerModelName = "phantom"
        dataset.ConvolutionKernel = "STANDARD"
        dataset.SeriesDescription = "LungScope synthetic phantom"

        dataset.Rows, dataset.Columns = array.shape[1], array.shape[2]
        dataset.PixelSpacing = [SPACING_XYZ[1], SPACING_XYZ[0]]  # (row, col) = (dy, dx)
        dataset.SliceThickness = SPACING_XYZ[2]
        dataset.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        dataset.ImagePositionPatient = [ORIGIN_XYZ[0], ORIGIN_XYZ[1], float(slice_z)]
        dataset.SliceLocation = float(slice_z)
        dataset.InstanceNumber = index + 1
        dataset.SamplesPerPixel = 1
        dataset.PhotometricInterpretation = "MONOCHROME2"
        dataset.BitsAllocated = 16
        dataset.BitsStored = 16
        dataset.HighBit = 15
        dataset.PixelRepresentation = 1  # signed: HU go negative
        dataset.RescaleIntercept = 0.0
        dataset.RescaleSlope = 1.0
        # HU are already the stored values, so a single application of 0/1 is a no-op
        # and the loader's slope/intercept step is still exercised.
        dataset.PixelData = np.ascontiguousarray(array[index]).tobytes()
        dataset.save_as(str(directory / f"slice_{index:04d}.dcm"), enforce_file_format=True)

    return directory


def make_phantom(out: Path, *, seed: int | None = None) -> dict:
    """Build every representation and return the truth dict."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    spheres = SPHERES
    if seed is not None:
        rng = np.random.default_rng(seed)
        spheres = tuple(
            Sphere(sphere.name, tuple(np.asarray(sphere.center_xyz) + rng.uniform(-3, 3, size=3)),
                   sphere.diameter_mm, sphere.hu)
            for sphere in SPHERES
        )
    array = build_array(spheres)
    truth = build_truth(array, spheres)
    if seed is not None:
        truth["seed"] = seed
    (out / "truth.json").write_text(json.dumps(truth, indent=2), encoding="utf-8")
    write_mhd(array, out / "phantom.mhd")
    write_dicom(array, out / "dicom")
    return truth


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the LungScope synthetic phantom CT.")
    parser.add_argument(
        "--out",
        default="data/fixtures/phantom",
        help="output folder (default: data/fixtures/phantom)",
    )
    parser.add_argument("--seed", type=int, help="generate reproducibly shifted sphere locations")
    args = parser.parse_args(argv)

    truth = make_phantom(Path(args.out), seed=args.seed)
    print(f"phantom written to {Path(args.out).resolve()}")
    for sphere in truth["spheres"]:
        print(
            f"  {sphere['name']:20s} d={sphere['diameter_mm']:5.1f} mm  "
            f"HU={sphere['hu']:5d}  voxels={sphere['voxel_count']:6d}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
