# ARCHITECTURE.md — what is being built

Reference only. Steps in `STEPS.md` point to sections here by number. Do not change this file; record deviations in `MODEL.md`.

## 1. Goal

Input: one volumetric chest CT, as a DICOM series or as `.mhd` + `.raw`.
Output, for every detected nodule:

```json
{
  "nodule_id": 1,
  "position_mm": [42.1, -76.3, 115.6],
  "coordinate_system": "DICOM_LPS",
  "location": "Right lung, upper third (approximate)",
  "diameter_long_mm": 9.1,
  "diameter_short_mm": 7.7,
  "diameter_mean_mm": 8.4,
  "volume_mm3": 250.0,
  "solidity": "part-solid",
  "solidity_probs": {"ggo": 0.1, "part_solid": 0.7, "solid": 0.2},
  "calcification": false,
  "calcification_prob": 0.04,
  "detection_confidence": 0.94,
  "model_versions": {"detector": "v1", "segmenter": "v1", "classifier": "v1"}
}
```

plus a segmentation mask and Grad-CAM volumes per nodule, shown in a browser dashboard.

Not goals for version 1: clinical use, automatic Fleischner recommendations, true lobe labelling, solid-component measurement of part-solid nodules, 2D image input.

## 2. System

```
CT (DICOM series | .mhd+.raw)
   │  io.load_scan  → HU array (Z,Y,X) + geometry
   ▼
Model A  Detector    3D RetinaNet (ResNet-50 + FPN), MONAI      → boxes + scores, 3D NMS
   ▼
ROI extraction       nodule-centred crops at 1 mm isotropic
   ├──► Model B  Segmenter   3D SegResNet, 96³, 1 channel       → binary mask
   │        ▼
   │    Measurement engine   pure geometry on the mask          → centre (LPS mm), diameters, volume
   └──► Model C  Classifier  3D ResNet-18, 64³, 2 HU channels   → solidity (3-way) + calcification (binary)
            ▼
        Grad-CAM             one 3D heat volume per target      → solid / part-solid / GGO / calcification
   ▼
Backend  FastAPI     upload → job → results JSON + PNG slices (ct | mask | cam)
   ▼
Frontend single HTML Grad-CAM Analysis Board + Fleischner summary + patient + review + report
```

Detection, segmentation and classification are learned. Position, diameter and volume are computed from the predicted mask. The three models are trained separately and joined only at inference.

## 3. Models

### 3.1 Model A — detector
- MONAI `RetinaNetDetector`, 3D ResNet-50 + FPN backbone, 3D NMS. Losses, optimiser and anchors are the bundle's own.
- Start from the MONAI model-zoo bundle `lung_nodule_ct_detection` (pretrained on LUNA16 folds 1–9, validated on fold 0). Use the bundle's own spacing (0.703125 × 0.703125 × 1.25 mm), patch size (192 × 192 × 80), anchors and intensity window. Do not override them. For fine-tuning, start with a learning rate 10× lower than the bundle's.
- Then fine-tune on our training split and keep whichever checkpoint scores higher on validation.
- Leakage rule: the bundle saw part of LUNA16 during its training. Read the bundle's data-split file and make sure no test-split patient was in the bundle's training set (section 5.4).

### 3.2 Model B — segmenter
- MONAI `SegResNet`, `spatial_dims=3, in_channels=1, out_channels=1`, input 96×96×96 at 1 mm, HU window −1000..400 scaled to 0..1.
- Loss `DiceCELoss(sigmoid=True)`. Optimiser AdamW, lr 2e-4, weight decay 1e-4, cosine decay, AMP.
- Training crops are centred on the ground-truth nodule with random jitter up to 8 mm, so the model tolerates detector offsets.

### 3.3 Model C — classifier
- MONAI 3D `resnet18`, `n_input_channels=2`, first conv stride 1 and no max-pool, so that a 64³ input leaves an 8³ feature map in `layer4`. This matters: with the default stride the map is too coarse for Grad-CAM.
- Input channels: channel 0 = HU −1000..400, channel 1 = HU −200..1500, each scaled to 0..1.
- One linear layer on the pooled features outputs 4 logits in a single tensor: `[ggo, part_solid, solid, calcification]`. Softmax over the first three, sigmoid on the fourth. A single output tensor keeps Grad-CAM simple (target index 0–3).
- Loss: weighted cross-entropy (solidity) + λ · weighted BCE (calcification), λ = 1.0 to start. Each loss is masked where its label is missing.
- Check the constructor argument names against the installed MONAI version before using them.

### 3.4 Grad-CAM
- `monai.visualize.GradCAM` on the classifier, target layer `layer4`, one map per target index, upsampled to 64³, normalised 0..1.
- It explains the classifier's solidity and calcification outputs. It does not explain the detector.
- Stored per nodule as `cam_<target>.npz`. Reported with it: `cam_inside_mask_ratio` = share of total activation that falls inside the predicted mask dilated by 3 mm.

## 4. Conventions (bugs here are silent, so they are fixed rules)

- Arrays are `(Z, Y, X)`, dtype int16, values in HU.
- Physical points are `(x, y, z)` in mm, DICOM LPS.
- Only two functions convert between them: `voxel_to_world` and `world_to_voxel` in `src/lungscope/io/geometry.py`. No other code does index arithmetic with spacing or origin.
- Original spacing, origin and direction are kept for every scan and every ROI so results map back to the source scan.
- Images are resampled with linear interpolation, masks with nearest-neighbour.
- Diameter: on the axial slice where the mask area is largest, `diameter_long_mm` is the longest in-plane extent, `diameter_short_mm` the longest extent perpendicular to it, `diameter_mean_mm` their average.
- Volume: voxel count × voxel volume.
- Location text: left/right from the lung mask, upper/middle/lower third from the lung's z-extent. Always suffixed "(approximate)". It is not a lobe label.

## 5. Data

### 5.1 What to download

| Item | Source | Format | Rough size | Used for |
| --- | --- | --- | --- | --- |
| LUNA16 | luna16.grand-challenge.org (files hosted on Zenodo) | `.mhd`+`.raw`, CSV | CSVs + one subset of images, ~13 GB (full set ~130 GB, not needed; see `JARVIS.md`) | detector targets, FROC |
| LIDC-IDRI | The Cancer Imaging Archive (also Imaging Data Commons) | DICOM, XML | ~125 GB | masks, solidity, calcification |
| LNDb (optional, later) | lndb.grand-challenge.org | `.mhd`+`.raw`, CSV | ~40 GB | external test only |
| MONAI bundle `lung_nodule_ct_detection` | MONAI model zoo | weights + configs | < 1 GB | detector starting point |

Sizes are approximate; check the real numbers on the source page before downloading. Allocate a 600 GB Jarvis filesystem; the per-item storage budget is in `JARVIS.md`. Record every dataset's licence text in `docs/DATA_LICENSES.md`. If a download needs a login, a form, or a licence click, stop and ask the human.

LUNA16 is a subset of LIDC-IDRI. The same patient appears in both. They are never treated as independent.

### 5.2 Software

Python 3.11, git, git-lfs, NVIDIA driver with CUDA. Python packages (resolve versions at step 01, then lock them): torch (CUDA build matching the driver), monai, pytorch-ignite, fire, SimpleITK, pydicom, pylidc, numpy, scipy, scikit-image, scikit-learn, pandas, lxml, pyyaml, pydantic, pydantic-settings, python-dotenv, fastapi, uvicorn[standard], python-multipart, pillow, matplotlib, tqdm, tensorboard, idc-index, pytest, httpx, pre-commit, detect-secrets. Later steps only: optuna.

Known risk: `pylidc` is old and may fail on current numpy or SQLAlchemy. If it does, pin the older library or add a small shim, and write what you did in `MODEL.md`.

### 5.3 Label policy (LIDC-IDRI)

- A nodule is a cluster of annotations from different readers that refer to the same lesion. Only nodules ≥ 3 mm have contours and ratings.
- Segmentation target: 50 % consensus mask of the readers in the cluster. Reader masks are kept too.
- Solidity from the median texture rating of the cluster: ≤ 1.5 → GGO, 2.5–3.5 → part-solid, ≥ 4.5 → solid, anything else → label missing.
- Calcification: rating 6 means absent, 1–5 mean a calcification pattern is present. Majority of readers decides; a tie → label missing.
- A missing label is never a negative. It is masked out of that loss.
- Expect heavy imbalance: most nodules are solid and non-calcified. Use class weights and balanced sampling.

### 5.4 Splits

- Split by patient, never by nodule, slice or crop. 70 % train, 15 % validation, 15 % test, stratified by nodule count where possible.
- A patient in LUNA16 and LIDC-IDRI gets one split for both.
- Test patients must not be in the pretrained bundle's training folds. That leaves two groups: LUNA16 fold 0 patients, and LIDC-IDRI patients that are not in LUNA16 at all (mostly thick-slice scans). Draw the test split from both in proportion, and report test results for the two groups separately as well as together.
- Detection ground truth, for every scan: LIDC nodules ≥ 3 mm marked by at least 3 readers (the LUNA16 rule). Nodules marked by 1–2 readers are "ignore": a detection on them is neither a hit nor a false positive.
- Split files live in `splits/` and are committed (they contain public dataset IDs only). Once step 05 passes they never change.
- The test split is not read by any code before step 13.

### 5.5 Augmentation

Two kinds, both on the training split only.

Online (during training): MONAI random flips, rotation ≤ 15°, zoom 0.9–1.1, small translation, Gaussian noise, Gaussian blur, HU shift ≤ ±20. For the classifier keep intensity changes mild, because absolute HU carries the solidity and calcification signal.

Offline (written to disk, with annotations): for each training nodule, K augmented nodule-centred sub-volumes (default K = 4, 128³ at 1 mm). Recipes:
- `geo` — flips, rotation, zoom, translation, mild elastic deformation.
- `int` — noise, blur, small HU shift, small contrast change.
- `acq` — simulated acquisition: thicker slices (down-sample z to 2.5 mm and back), sharper or smoother reconstruction kernel.
- `mix` — one transform from each of the above.

Each augmented sample is saved as:

```
data/augmented/<recipe>/<nodule_uid>_<k>/
    image.mhd + image.zraw    the transformed sub-volume, compressed, with valid geometry
    annotation.xml            LIDC-style XML regenerated from the transformed mask
    meta.json                 source patient, source nodule, recipe, random seed, exact transform parameters
```

The XML uses the LIDC structure (reading session → nodule → characteristics → one ROI per slice with z-position and edge points), so the same reader loads original and augmented annotations. The same geometric transform is applied to image and mask. Ratings are copied from the source nodule. Diameter and volume are recomputed from the transformed mask, because zoom changes them.

## 6. Repository layout

```
START.md  MODEL.md  STEPS.md  ARCHITECTURE.md  README.md  ENVIRONMENT.md
.gitignore  .gitattributes  .env.example  .pre-commit-config.yaml
requirements.txt  requirements.lock  pyproject.toml
configs/            paths.yaml preprocess.yaml augment.yaml detector.yaml segmenter.yaml classifier.yaml
src/lungscope/
    io/             load.py geometry.py
    data/           manifest.py lidc.py luna.py splits.py xml_io.py
    preprocess/     pipeline.py lungmask.py
    measure/        geometry.py
    augment/        online.py offline.py
    models/         detector.py segmenter.py classifier.py
    train/          detector.py segmenter.py classifier.py common.py
    eval/           froc.py seg_metrics.py cls_metrics.py end_to_end.py
    explain/        gradcam.py
    weights/        registry.py stage.py
    pipeline/       infer.py
    settings.py
backend/            app.py jobs.py render.py
frontend/           index.html   reference/dashboard_demo.html
model_weights/      MANIFEST.json  detector/ segmenter/ classifier/     (tracked, Git LFS)
scripts/            precommit_guard.py make_phantom.py download_*.py publish_weights.py bundle_check.py
                    jarvis_bootstrap.sh remote_env.sh run_gate.sh remote_test.sh remote_job.sh
tests/              step00/ … step16/, each with local/ and remote/
splits/             train.csv val.csv test.csv                          (tracked)
docs/               DATA_LICENSES.md HISTORY.md EDA.md EVALUATION.md
data/  runs/  storage/       (gitignored; on Jarvis these live under /home/jl_fs)
JARVIS.md  .claude/skills/lungscope/SKILL.md  scripts/jarvis_bootstrap.sh
```

## 7. Model weights section

`model_weights/` is the only place the backend loads weights from. It never reads `data/` or `runs/`.

After every training run that meets its floor, the checkpoint is staged on the instance, downloaded, and registered by `scripts/publish_weights.py` (exact order in `JARVIS.md` "Getting weights back"). The result is `model_weights/<model>/<version>.pt` and an entry in `model_weights/MANIFEST.json`:

```json
{
  "classifier": {
    "active": "v1",
    "versions": {
      "v1": {
        "file": "classifier/v1.pt",
        "sha256": "…",
        "created": "2026-11-20",
        "git_commit": "…",
        "architecture": {"...constructor arguments...": "..."},
        "preprocessing": {"...spacing, crop size, HU windows...": "..."},
        "trained_on": "LIDC-IDRI train split, recipe mix",
        "metrics": {"val_macro_f1": 0.0, "val_calc_auroc": 0.0},
        "thresholds": {"calcification": 0.5}
      }
    }
  }
}
```

The manifest carries the architecture arguments and preprocessing settings, so the weights can be rebuilt and used without any training config. `weights.registry.load_weights` checks the sha256 before loading.

Standalone rule: a copy of the repo containing only `src/`, `backend/`, `frontend/`, `model_weights/`, `pyproject.toml` and `requirements.txt` must be able to analyse a scan it has never seen. Step 16 tests this.

Weight files are tracked with Git LFS. If the remote has no LFS, keep the manifest in git, upload the files as release assets, and put the download URL in the manifest.

## 8. Backend API

| Method and path | Purpose |
| --- | --- |
| `GET /api/health` | service status, GPU available, active weight versions |
| `POST /api/scans` | upload: a `.zip` of one DICOM series, or `.mhd` + `.raw` |
| `POST /api/scans/{id}/infer` | start analysis, returns a job id |
| `GET /api/jobs/{id}` | queued / running (with stage) / done / failed |
| `GET /api/scans/{id}/nodules` | list of nodule records (section 1) |
| `GET /api/scans/{id}/nodules/{n}/board` | ROI shape, spacing, available targets, probabilities, `cam_inside_mask_ratio` |
| `GET /api/scans/{id}/nodules/{n}/slice?plane=&index=&layer=&target=` | PNG. `plane` axial/coronal/sagittal, `layer` ct/mask/cam |
| `GET /` | serves `frontend/index.html` |

One in-process worker, one job at a time on the GPU. Uploads and results go under `storage/` (gitignored). Zip extraction refuses absolute paths, `..`, symlinks, and archives over a size limit. No patient names or IDs in logs. If `LUNGSCOPE_API_TOKEN` is set, every `/api/` call needs it as a bearer token.

## 9. Frontend

One self-contained `frontend/index.html`: inline CSS and vanilla JS, no CDN, no build step. It keeps the look, the five tabs and the wording of `frontend/reference/dashboard_demo.html`. Changes:

1. An upload control and a job-status line at the top.
2. The "CT Scan Viewer" panel becomes the "Grad-CAM Analysis Board":
   - three linked panes side by side: CT, CT + segmentation outline, CT + Grad-CAM heat overlay;
   - target selector: Solid / Part-solid / Ground-glass / Calcification;
   - plane selector, slice slider, mouse-wheel scrolling, heat-opacity slider;
   - probability bars for the four targets, and the `cam_inside_mask_ratio` value;
   - one line of fixed text: Grad-CAM shows where the classifier looked, it is not a measurement.
3. Stats, findings, charts and report tables are filled from the API instead of the hard-coded array.
4. The Fleischner tab, patient tab, review tab and report keep their current behaviour: no automatic recommendation, radiologist confirmation required, report marked not for clinical use.
5. `?demo=1` loads the built-in sample data so the page still opens without a backend.

Keep the existing visual style. Do not add gradients, emoji, animations or new colours.

## 10. Sanity floors

These are not accuracy targets and not clinical thresholds. They are levels below which the cause is almost certainly a bug (wrong geometry, wrong labels, leakage in reverse). They were chosen as rough expectations for these public datasets. A result below a floor means: debug, do not tune.

| Check | Floor |
| --- | --- |
| Detector, validation sensitivity at 1 false positive per scan | ≥ 0.80 |
| Segmenter, validation mean Dice vs consensus mask | ≥ 0.70 |
| Classifier, validation solidity macro-F1 | ≥ 0.50 |
| Classifier, validation calcification AUROC | ≥ 0.85 |
| Phantom sphere 8 mm: diameter error | ≤ 1.0 mm |
| Phantom sphere 8 mm: volume error | ≤ 10 % |
| Phantom: world-coordinate round trip | ≤ 0.01 mm |

Real acceptance thresholds are set by the human after the first full evaluation in step 13.

## 11. Hardware assumption

One Jarvis Labs L4 container (24 GB) in region IN2, with a persistent filesystem at `/home/jl_fs` for all data and runs. Layout and rules are in `JARVIS.md`. Use AMP everywhere. Batch sizes: detector as in the bundle (reduce if memory runs out), segmenter 2–4, classifier start at 8. Every training script must resume from its last checkpoint, because sessions may be cut off.
