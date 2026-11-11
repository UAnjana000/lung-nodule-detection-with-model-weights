# Step 06 — preprocessing and cache: what the numbers are and why

`STEPS.md` step 06 asks for one thing above all: the same arrays at training time and at
inference time. So every number lives in `configs/preprocess.yaml` and is read through
`lungscope.config`. Nothing in `preprocess/` hard-codes a spacing, a crop size or a window.

## The detector cache is not our choice

The detector starts from the MONAI model-zoo bundle `lung_nodule_ct_detection`, whose weights
were trained on a specific grid. Its `configs/inference.json` decides four things, and all four
are copied into `preprocess.yaml` under `bundle:` rather than chosen here:

| Bundle setting | Value | Where it came from |
| --- | --- | --- |
| `Orientationd.axcodes` | `RAS` | `preprocessing.transforms` |
| `Spacingd.pixdim` | `0.703125 x 0.703125 x 1.25 mm` | `preprocessing.transforms` |
| `ScaleIntensityRanged` | `-1024 .. 300 -> 0 .. 1` | `preprocessing.transforms` |
| Box mode | `cccwhd` (centre, then width/height/depth) | `postprocessing`, `ConvertBoxModed` |

Because the bundle reads with `affine_lps_to_ras: true` and reports boxes in RAS, the cache is
written in RAS too. `pipeline._ras_geometry` is the single place our LPS world meets that.

**One bug worth remembering.** The first version built the affine as
`direction @ diag(spacing[::-1])`, forgetting the `(z, y, x) -> (x, y, z)` permutation that
`Scan.affine` applies via `FLIP`. It still inverted consistently, so a round-trip test passed
while every sphere centre landed on the body instead of the nodule. The gate therefore checks
the **HU at the mapped voxel**, not just that mapping back returns the same number.

**A second one.** `resample` documented "linear for images" but called
`ndimage.zoom(..., order=3)`. Cubic is slower on a 512x512x300 volume and is not what MONAI's
`Spacingd` does, so the two would not have matched. It is now `order=1`.

## The two windows

| Use | Window | Why |
| --- | --- | --- |
| Segmenter, channel 0 | `-1000 .. 400` | `ARCHITECTURE.md` §3.2 |
| Classifier, channel 0 | `-1000 .. 400` | wide: the whole lung parenchyma |
| Classifier, channel 1 | `-200 .. 1500` | narrow: separates 400 HU calcification from 50 HU solid |

On the phantom the calcified sphere (400 HU) peaks at 0.353 in channel 1 and the solid one
(50 HU) at 0.147, so the channel does what the classifier needs it for. The gate asserts that
ordering rather than the absolute numbers.

## The lung mask

A threshold at `-320 HU` alone is not enough: it also selects the air the patient is lying in,
which on the phantom produced a mask covering **72 %** of the volume. Dropping components that
touch the volume border takes that to **12 %** and leaves exactly two equal components, which is
what `describe_location` needs in order to say "left" or "right".

Third-of-lung is computed in **world** millimetres, not slice indices. In LPS `+z` is superior,
so a higher slice index is the upper third; the first version had it backwards and put every
superior nodule in the lower third.

## Results

| Cache | Coverage | Size |
| --- | --- | --- |
| `processed/nodules/` | train 1,976 / 1,976, val 413 / 413, test 0 | see MODEL.md |
| `processed/detector/` | every train and val series, test 0 | see MODEL.md |

No test subject appears in either cache, which `STEPS.md` requires and the remote gate checks by
joining the cache back against `test.csv`.
