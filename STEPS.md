# STEPS.md — the build, one gated step at a time

This file is the plan. Gate numbers do not change. `MODEL.md` records progress.

Infrastructure, 2026-11-20: live compute is Google Colab and persistent storage is Google Drive (`gdrive:lungscope/`). The workstation is for local tests. JarvisLabs is retired and must not be contacted. Steps 00–08 already passed under the earlier layout; their gate lines stay as the record of what passed.

## Operating rules (read every session)

1. Work on exactly one step: the one `MODEL.md` names. Read only that step.
2. Every step has a Gate. The step is done only when every gate line passes on a real run. "Should pass" is a fail. Paste the real output into the `MODEL.md` gate log.
3. Gate tests live in `tests/stepNN/local/` (need git or only repo files; run `uvx pytest tests/stepNN/local -q` on your machine) and `tests/stepNN/remote/` (need the venv, data or GPU; run `scripts/remote_test.sh NN`). Details in `JARVIS.md`. Write the tests from the gate lines of the step, with the exact numbers given. Both folders must pass. Never weaken a test or a number to get a pass. If a gate looks wrong, set `Status: BLOCKED` and ask the human.
4. Before every commit run `python scripts/precommit_guard.py`. It must print `GUARD OK`.
5. After a passed gate, in this order: update `MODEL.md` (status, function map, commands, gate log, next action) → `git add -A` → `git status` (read it) → `git commit -m "step NN: <title>"` → `git tag step-NN-pass`.
6. Three failed gate attempts on one step: set `Status: BLOCKED`, write what you tried and the last error, commit as `step NN: blocked`, stop.
7. To undo a broken step: `git stash -u` or `git checkout -- .`, back to the last `step-*-pass` tag. Never rewrite history.
8. Secrets live only in `.env`. Read them through `lungscope.settings`. Never print, log, echo or commit a secret value. Never put one in a command line.
9. Nothing from `data/`, `runs/` or `storage/` is ever committed.
10. The test split is not opened before step 13. Validation is for choosing; test is for one final report.
11. GPU work and data-dependent gates run on Google Colab through `python scripts/colab_guard.py`. Persistent files live on Google Drive (`gdrive:lungscope/`). Do not contact JarvisLabs, even if Drive fails. The historical pause contract stays in source so the step 01 gate still reads it: **The instance is paused by default: run every gate, job and one-off remote command through `python scripts/idle_guard.py gate|job|exec|guard`, which resumes, runs and then pauses in a `finally`. A bare `jl exec` or `jl resume` is forbidden.** `scripts/idle_guard.py` now refuses to execute `jl`. Active training uses `colab_guard.py`, checkpoints to Drive, and accepts `--resume`.
12. Try everything first on the tiny set (the phantom plus 5 real scans) before the full dataset.
13. When a function is written, add it to the `MODEL.md` function map in the same step.
14. Do not invent numbers. Every metric in any file comes from a command you ran.
15. If something needs a login, payment, licence acceptance or a human decision, stop and ask.
16. Before steps 03, 06, 08 and 09 apply the disk rule in `JARVIS.md` "Storage budget". After each of those steps, write the real size of what it produced into `MODEL.md` Data status.
17. A non-critical validation failure is recorded in `SKIPPABLE.md` as DEFERRED and does not by itself stop later steps. Gate numbers stay as written. A deferred gate is not tagged `step-NN-pass`.

Each step below has: Goal, Read first, Do, Functions (contracts), Gate, Record.

---

## Step 00 — Repository, ignore rules, secret guard

Goal: a git repo where data and secrets cannot be committed by accident.

Read first: `ARCHITECTURE.md` §6.

Do:
1. `git init` (if needed). Confirm `.gitignore`, `.gitattributes`, `.env.example` exist. Create the folder tree from §6 with a `.gitkeep` where empty.
2. `git lfs install`. If git-lfs is missing, install it or ask the human.
3. Copy `.env.example` to `.env`. Leave values for the human to fill.
4. Write `scripts/precommit_guard.py`. It inspects staged files (`git diff --cached --name-only`) and fails if any of these is true:
   - a staged path is `.env` or matches a secret pattern in `.gitignore`;
   - a staged file has a data extension (`.dcm .mhd .raw .zraw .nii .nii.gz .npy .npz .h5 .xml .zip`) outside `frontend/`;
   - a staged file is larger than 5 MB and not under `model_weights/`;
   - a staged path starts with `data/`, `runs/` or `storage/`;
   - staged text contains something that looks like a real key: 20 or more characters of `[A-Za-z0-9._-]` directly after `KEY=`, `TOKEN=`, `SECRET=` or `Bearer `, or a `-----BEGIN ... PRIVATE KEY-----` header. The bare words (for example `Bearer ` in backend code, or an empty `TOKEN=` in `.env.example`) must not trigger it.
   On success it prints `GUARD OK`.
5. Write `.pre-commit-config.yaml` running `detect-secrets` and the guard. (It is installed in step 01.)
6. Write a first `README.md`: one paragraph on what the project is, "not for clinical use", and "start at START.md".

Gate (`tests/step00`):
- `git check-ignore -q` succeeds for each of: `.env`, `data/raw/x.dcm`, `data/a.mhd`, `runs/x/model.pt`, `storage/u.zip`, `.venv/x`, `foo.npz`.
- `git check-ignore -q` fails (not ignored) for: `model_weights/classifier/v1.pt`, `.env.example`, `src/lungscope/settings.py`, `src/lungscope/data/lidc.py`, `splits/train.csv`, `scripts/run_gate.sh`.
- A staged file containing only `headers = {"Authorization": "Bearer " + token}` passes the guard.
- The repo folder is named `lungscope`.
- Create a throw-away file `tmp_leak.txt` containing `API_KEY=abcd1234abcd1234abcd1234abcd1234`, stage it, run the guard: it must fail. Unstage and delete it: guard prints `GUARD OK`.
- `git ls-files` contains no `.env`.

Record: repo root path in `MODEL.md`.

---

## Step 01 — Jarvis compute and the dedicated environment

Goal: a Jarvis L4 instance with the data filesystem attached, and one locked venv on it.

Read first: `JARVIS.md` (all of it).

Do:
1. Check `jl status` works and `~/.claude/skills/jarvislabs/SKILL.md` exists. If not, ask the human to run `bash scripts/jarvis_bootstrap.sh`. Never ask for the token in chat.
2. Ask the human for the budget and write it in `MODEL.md`. Then create the filesystem and the instance as in `JARVIS.md`, with their approval.
3. Write `pyproject.toml` with a `[project]` table listing the dependencies from `ARCHITECTURE.md` §5.2 without `torch` (`jl run .` installs from it). Write the same list to `requirements.txt` for people running the standalone bundle.
4. Write `scripts/remote_env.sh`, `scripts/run_gate.sh`, `scripts/remote_job.sh` and `scripts/remote_test.sh` as described in `JARVIS.md`. Run a first `jl run .` that only prints versions; this creates `/home/lungscope/.venv`.
5. Produce `requirements.lock` from the remote venv. Locally: `uv tool install pre-commit`, `uv tool install detect-secrets`, `pre-commit install`, `detect-secrets scan > .secrets.baseline`.
6. Write `src/lungscope/settings.py`.
7. Write `ENVIRONMENT.md`: remote venv path `/home/lungscope/.venv`, Jarvis template, Python, torch, CUDA, GPU and memory, filesystem id and mount, and how to rebuild on a fresh instance (`jl create ... --fs-id`, then `jl run . --script scripts/run_gate.sh --on <id> -- 01`).

Functions:
- `settings.get_settings() -> Settings` — loads `.env` with pydantic-settings; fields for every name in `.env.example`; resolves `data_dir`, `storage_dir`, `weights_dir`, `repo_root`. Its `__repr__` hides secret values.

Gate (`tests/step01`):
- `python -c "import sys; print(sys.prefix)"` prints `/home/lungscope/.venv`.
- `python -c "import torch; print(torch.cuda.is_available())"` prints `True`; `/home/jl_fs` is writable.
- Imports succeed: `monai, SimpleITK, pydicom, fastapi, lungscope` (the last one through `PYTHONPATH`).
- A file written to `/home/lungscope/tmp_probe.txt` is gone after the next `jl run .`, and a file written to `/home/jl_fs/tmp_probe.txt` is still there. (Confirms where generated files must go.) Remove the probe.
- `repr(get_settings())` contains no value from `.env`.
- `requirements.lock` exists and has more than 20 lines. No `.venv` in `git ls-files`.
- Free space on `/home/jl_fs` is printed and is at least 550 GB (600 GB filesystem). If lower, ask the human before step 03.
- The instance is paused at the end of the step (unless step 02 starts at once), and `MODEL.md` Compute is filled.

Record: the whole Environment section of `MODEL.md`.

---

## Step 02 — Scan loading, geometry, phantom

Goal: read both input formats into one structure, with coordinate conversion proven on a scan whose truth is known.

Read first: `ARCHITECTURE.md` §4.

Do:
1. Write `scripts/make_phantom.py`. It builds a synthetic CT: 160×256×256 voxels, spacing (x,y,z) = (0.7, 0.7, 1.25) mm, non-zero origin, air-filled "lungs" (−850 HU) in a body (40 HU), with three spheres at known LPS centres: 8 mm solid (50 HU), 12 mm ground-glass (−600 HU), 6 mm calcified (400 HU). It writes the same volume as `.mhd`+`.raw` and as a DICOM series, plus `truth.json` (centres in mm, diameters, volumes, HU), into a temp or `data/fixtures/phantom/` folder.
2. Write the loader and geometry functions.

Functions (`src/lungscope/io/`):
- `load.detect_format(path) -> "dicom" | "mhd"` — a folder or zip of DICOM files, or a `.mhd` file. Anything else raises `UnsupportedInput`.
- `load.load_scan(path) -> Scan` — `Scan` has `array` (Z,Y,X int16 HU), `spacing_xyz`, `origin_xyz`, `direction` (3×3), `series_uid`, `source_format`, `meta` (manufacturer, kernel, slice thickness if present). DICOM slices are ordered by position, rescale slope/intercept applied once, irregular slice spacing raises `BadGeometry`.
- `geometry.voxel_to_world(scan, zyx) -> xyz_mm` and `geometry.world_to_voxel(scan, xyz_mm) -> zyx` — use spacing, origin and direction. The only place this arithmetic exists.
- `geometry.resample(scan_or_array, new_spacing_xyz, is_mask) -> Scan` — linear for images, nearest for masks; geometry updated.
- `geometry.crop_roi(scan, center_xyz_mm, size_vox, spacing_xyz, pad_hu=-1000) -> Roi` — resampled, padded crop that remembers its own origin, so ROI voxels map back to world mm.

Gate (`tests/step02`):
- Phantom loaded from DICOM and from `.mhd` gives equal arrays (max abs difference 0) and equal geometry.
- `world_to_voxel(voxel_to_world(p))` returns `p` within 0.01 mm for 100 random points.
- For each sphere: the voxel at `world_to_voxel(truth centre)` has the sphere's HU ± 5.
- `crop_roi` around the 8 mm sphere at 1 mm: the sphere is in the centre voxel; converting the ROI centre back to world gives the truth centre within 0.5 mm.
- A folder with one slice removed from the middle raises `BadGeometry`. A `.png` raises `UnsupportedInput`.

---

## Step 03 — Download data, build the manifest

Goal: verified raw data on disk and one table listing every scan.

Read first: `ARCHITECTURE.md` §5.1, `JARVIS.md` "Data downloads".

Do:
0. All downloads run on the instance into `/home/jl_fs/data/raw/`, as detached `jl run` jobs.
1. Write `scripts/download_luna16.py`, `scripts/download_lidc.py`, `scripts/download_bundle.py`. Each is resumable, writes under `data/raw/`, and verifies file counts (and checksums where the source gives them). Find the current official download method on each source page; do not guess URLs. LIDC-IDRI can come through TCIA tools or the `idc-index` package.
2. Download LUNA16 `subset0` and the LIDC-IDRI series of 5 of its scans first (the tiny set). Run the loader on them. Then start the full LIDC-IDRI download as a detached job and log it under Active jobs.
3. Save licence texts to `docs/DATA_LICENSES.md`.
4. Build the manifest.

Functions (`src/lungscope/data/manifest.py`):
- `build_manifest() -> DataFrame` saved to `data/manifests/scans.parquet` — one row per scan: `dataset, patient_id, study_uid, series_uid, path, format, n_slices, spacing_x/y/z, slice_thickness, manufacturer, kernel, has_xml, xml_path, readable, error`.
- `match_luna_to_lidc(manifest) -> DataFrame` — joins LUNA16 `seriesuid` to the LIDC series with the same UID; adds `patient_id` to LUNA16 rows.

Gate (`tests/step03`):
- LUNA16: all 888 series UIDs from the LUNA16 CSVs are found among the LIDC-IDRI series (images from one subset only, per `JARVIS.md`), every one `readable`. LIDC-IDRI: about 1,010 patients and 1,018 CT series (record the exact numbers found; if they differ by more than 5 from these, stop and ask).
- Every LUNA16 scan has a matched LIDC `patient_id` (100 %).
- `load_scan` succeeds on 20 randomly chosen scans from each dataset.
- For 10 matched pairs, the LUNA16 `.mhd` volume and the LIDC DICOM volume have the same shape and the same world position for the centre voxel within 1 mm.
- Bundle downloaded; its configs and the LUNA16 data-split files are present. The series the bundle trained on (folds 1–9) are saved to `data/manifests/bundle_train_series.txt`; the count is about 800 and none of them is in `subset0`.
- `git status` shows nothing from `data/`.

Record: Data status table; unreadable scans under Known issues.

---

## Step 04 — Annotations, labels, EDA

Goal: per-nodule masks and labels for LIDC-IDRI, checked against an independent source.

Read first: `ARCHITECTURE.md` §5.3.

Do:
1. Configure `pylidc`: it needs `~/.pylidcrc` pointing at the DICOM folder. Have `scripts/remote_env.sh` write that file on every run, because the container's home outside `/home` is reset on pause. If pylidc cannot be made to work, use only your own XML reader from step 08's `xml_io.read_lidc_xml` (write it now) and note it in `MODEL.md`.
2. Build the nodule table and the masks.
3. Write `docs/EDA.md` with tables only (no patient images committed): nodules per scan, diameter histogram bins, label counts for solidity and calcification, missing-label counts, reader-agreement summary, spacing and slice-thickness distribution, manufacturer counts.
4. Look at 20 random nodules as overlay images saved under `reports/eda/` (gitignored) and confirm each outline sits on a nodule.

Functions (`src/lungscope/data/lidc.py`, `luna.py`):
- `lidc.cluster_nodules(scan_row) -> list[NoduleCluster]` — groups reader annotations of the same lesion.
- `lidc.consensus_mask(cluster, level=0.5) -> (mask_zyx, bbox)` — in the scan's voxel grid; reader masks kept.
- `lidc.resolve_labels(cluster) -> dict` — `solidity` in {ggo, part_solid, solid, None}, `calcification` in {True, False, None}, `n_readers`, raw ratings.
- `lidc.build_nodule_table() -> DataFrame` saved to `data/manifests/nodules.parquet` — `nodule_uid, patient_id, series_uid, center_xyz_mm, diameter_mm, volume_mm3, n_readers, solidity, calcification, mask_path`.
- `luna.load_luna_annotations() -> DataFrame` — `series_uid, center_xyz_mm, diameter_mm`.

Gate (`tests/step04`):
- At least 95 % of LUNA16 annotation centres fall inside, or within 3 mm of, a consensus mask of a nodule from the same series with `n_readers ≥ 3`. (This checks masks and coordinates against data produced by someone else.)
- For those matched nodules, median absolute difference between our diameter and the LUNA16 diameter is ≤ 1.5 mm.
- Label counts are printed; each of ggo, part_solid, solid, calcified has at least 30 nodules. No nodule has a label derived from a missing rating.
- Every `mask_path` exists and its mask is non-empty.
- `docs/EDA.md` exists and every number in it came from the tables.

---

## Step 05 — Patient-level splits

Goal: frozen train/val/test lists with no leakage.

Read first: `ARCHITECTURE.md` §5.4.

Functions (`src/lungscope/data/splits.py`):
- `make_splits(seed=17) -> None` — writes `splits/train.csv`, `val.csv`, `test.csv` with `patient_id, n_nodules`. Test patients are drawn only from patients none of whose series is in `bundle_train_series.txt`.
- `assert_no_leakage() -> None` — raises if any patient is in two splits, or any test patient's series is in the bundle training list.
- `split_of(patient_id) -> str` and `load_split(name, allow_test=False)` — `load_split("test")` raises unless `allow_test=True`.

Gate (`tests/step05`):
- `assert_no_leakage()` passes. Every patient in the manifest is in exactly one split.
- Sizes are within 3 points of 70/15/15.
- The test split contains both LUNA16 fold 0 patients and non-LUNA16 patients; each test patient is labelled with its group in `test.csv`.
- Each split contains at least 5 nodules of each solidity class and 5 calcified nodules.
- A grep of `src/` and `tests/` finds no `allow_test=True` (it is allowed only from step 13).

Record: split sizes. From now on the split files are read-only.

---

## Step 06 — Preprocessing and cache

Goal: fast, identical inputs for training and inference.

Do: put every number (spacings, crop sizes, HU windows) in `configs/preprocess.yaml`. Training and inference both read this file; nothing is hard-coded twice.

Functions (`src/lungscope/preprocess/`):
- `pipeline.window_hu(array, lo, hi) -> float32 in 0..1`.
- `pipeline.make_segmenter_input(roi) -> tensor (1,96,96,96)`.
- `pipeline.make_classifier_input(roi) -> tensor (2,64,64,64)` — two HU windows.
- `pipeline.build_cache(split) -> None` — for each nodule in the split, a 128³ 1 mm crop of image and consensus mask saved compressed (`np.savez_compressed`) as `data/processed/nodules/<nodule_uid>.npz` with its geometry. Skips existing files.
- `pipeline.build_detector_cache(split) -> None` — each full scan in the split resampled to the MONAI bundle's spacing and orientation, saved as `data/processed/detector/<series_uid>.nii.gz` with a JSON of world-coordinate boxes in the bundle's format. Skips existing files. Train and val only.
- `lungmask.lung_mask(scan) -> mask` — threshold plus connected components; used for the location text and to drop detections outside the lungs.
- `lungmask.describe_location(scan, lung_mask, xyz_mm) -> str` — per §4.

Gate (`tests/step06`):
- On the phantom: classifier input has shape (2,64,64,64), both channels in 0..1; the calcified sphere is brighter than the solid sphere in channel 1.
- Cached mask volume (voxel count × 1 mm³) equals the original-grid mask volume within 10 % for 50 random nodules.
- Nodule cache and detector cache exist for all train and val items; no test item is cached. A detector-cache scan reloaded and mapped back to world coordinates puts 20 random LUNA16 nodule centres inside their boxes.
- Real sizes of both caches are written in `MODEL.md`.
- `lung_mask` on the phantom covers both lungs and excludes the body; `describe_location` returns the correct side for each sphere.

---

## Step 07 — Measurement engine

Goal: position, diameter and volume from a mask, by geometry only.

Read first: `ARCHITECTURE.md` §4.

Functions (`src/lungscope/measure/geometry.py`):
- `measure_nodule(mask, roi_geometry) -> dict` — `position_mm` (mask centroid through `voxel_to_world`), `diameter_long_mm`, `diameter_short_mm`, `diameter_mean_mm`, `volume_mm3`, `bbox_mm`. Uses the largest connected component. Empty mask → `None`.

Gate (`tests/step07`):
- Phantom spheres with perfect masks: 8 mm and 12 mm spheres give `diameter_mean_mm` within 1.0 mm and volume within 10 %; centre within 0.7 mm of truth.
- An ellipsoid mask of 10×6×6 mm gives long ≈ 10 and short ≈ 6, each within 1.0 mm.
- An empty mask returns `None`; a mask with two blobs measures the larger.

---

## Step 08 — Augmentation, with XML annotations for augmented data

Goal: online transforms for training, and an on-disk augmented set where every sample has its own LIDC-style XML.

Read first: `ARCHITECTURE.md` §5.5.

Do: put recipes and K in `configs/augment.yaml`. Generate on 20 training nodules first, pass the gate, then generate the full set as a detached job.

Functions:
- `data/xml_io.write_lidc_xml(mask, roi_geometry, ratings, path) -> None` — traces the mask outline on every axial slice and writes the LIDC structure (reading session, nodule id, characteristics, one ROI per slice with z-position, inclusion flag, edge points).
- `data/xml_io.read_lidc_xml(path, geometry) -> list[ReaderNodule]` — returns masks and ratings. Works on the files `write_lidc_xml` makes and on original LIDC XML.
- `augment/online.get_train_transforms(model_name, recipe) -> Compose` — `model_name` in {detector, segmenter, classifier}; `recipe` in {none, geo, int, acq, mix}. Geometric transforms act on image and mask together.
- `augment/offline.augment_nodule(nodule_uid, recipe, k, seed) -> Path` — writes one sample folder as in §5.5.
- `augment/offline.generate_augmented_set(recipe, k) -> DataFrame` — training split only; writes `data/augmented/<recipe>/index.parquet`.
- `augment/offline.load_augmented(sample_dir) -> (roi, mask, labels)` — loads through `load_scan` and `read_lidc_xml`, the same path as real data.

Gate (`tests/step08`):
- Round trip: `read_lidc_xml(write_lidc_xml(mask))` versus the mask: mean Dice ≥ 0.90 over 50 nodules, centroid shift ≤ 1 voxel.
- If pylidc works: `read_lidc_xml` on 20 original LIDC XML files gives masks with mean Dice ≥ 0.90 against pylidc's masks for the same reader annotations.
- For 20 augmented samples: the mask from `annotation.xml` overlaps the transformed mask stored in memory with Dice ≥ 0.90; the image is not equal to the source image; `image.mhd` loads through `load_scan`.
- Zoom check: a sample made with zoom 1.1 has a recomputed `diameter_mean_mm` between 1.05× and 1.15× the source.
- Every patient in every `index.parquet` is a training patient. Zero val or test patients.
- `meta.json` holds the seed and transform parameters; rerunning with the same seed reproduces the same array.
- `int` and `acq` samples keep the mean HU inside the mask within 30 HU of the source.
- Augmented images are written as compressed MetaImage (`image.mhd` + `image.zraw`); the full set's real size is in `MODEL.md`.

---

## Step 09 — Detector

Goal: a detector checkpoint that meets the floor on validation, published to `model_weights/`.

Read first: `ARCHITECTURE.md` §3.1, §7, §10.

Do:
1. Write `weights/registry.py`, `weights/stage.py` and `scripts/publish_weights.py` first (they are reused in steps 10 and 11). Publishing always follows the five-step order in `JARVIS.md` "Getting weights back".
2. Baseline: run the pretrained bundle unchanged on the validation split. Compute FROC. Record it.
3. Fine-tune from the bundle weights on the training split with online recipe `mix`, using the bundle's training configuration. First a 2-scan overfit test, then the full run as a detached job, with a learning rate 10× lower than the bundle's.
4. Choose the better of baseline and fine-tuned by validation sensitivity at 1 FP/scan. Publish it.

Functions:
- `models/detector.build_detector(arch_args) -> detector`.
- `train/detector.py` CLI: `python -m lungscope.train.detector --config configs/detector.yaml [--resume] [--tiny]`.
- `eval/froc.compute_froc(predictions, truths, ignores) -> dict` — sensitivity at 0.125, 0.25, 0.5, 1, 2, 4, 8 FP/scan. A hit = predicted centre within the nodule radius of a true centre. Truths and ignores as defined in `ARCHITECTURE.md` §5.4; a detection on an ignore region counts as nothing.
- `weights/stage.py` CLI: `python -m lungscope.weights.stage <model> <run_dir>` — see `JARVIS.md` "Getting weights back".
- `scripts/publish_weights.py --register <model> <version>` — local, standard library only: checks sha256 of the downloaded file against its `.json`, updates `MANIFEST.json`, sets `active`.
- `weights/registry.load_weights(model_name, version="active") -> (model, preprocessing)` — verifies sha256, rebuilds the model from the manifest alone.

Gate (`tests/step09`):
- `compute_froc` on a hand-made example (3 truths, 1 ignore, 5 predictions of which one lies on the ignore) returns the hand-computed values.
- Overfit test: on 2 scans the training loss falls below 20 % of its starting value.
- Phantom: the detector finds the 8 mm and 12 mm spheres within 3 mm of truth. (If the 6 mm calcified sphere is missed, record it; do not fail.)
- Validation sensitivity at 1 FP/scan ≥ 0.80 for the published checkpoint. The full FROC table for baseline and fine-tuned is in `docs/EVALUATION.md`.
- `load_weights("detector")` works in a fresh Python process with `LUNGSCOPE_DATA_DIR` and `LUNGSCOPE_RUNS_DIR` pointed at empty folders, and gives the same detections on the phantom.
- Local: `MANIFEST.json` entry has sha256, architecture, preprocessing, metrics, git commit. The `.pt` file is listed by `git lfs ls-files` after `git add`.

Record: Model weights table; which checkpoint won and why.

---

## Step 10 — Segmenter

Goal: masks good enough to measure from.

Read first: `ARCHITECTURE.md` §3.2.

Do: train three short comparable runs to choose the augmentation, then one full run.
1. Overfit test on 8 nodules.
2. Three runs of equal length (for example 30 epochs): recipe `none`; online `mix`; online `mix` plus the offline augmented set. Compare on validation.
3. Full run with the best recipe. Publish.

Functions:
- `models/segmenter.build_segmenter(arch_args)`.
- `train/segmenter.py` CLI with `--recipe`, `--use-offline-aug`, `--resume`, `--tiny`.
- `eval/seg_metrics.evaluate_segmenter(model, split) -> dict` — Dice, IoU, HD95, and, through `measure_nodule`, diameter MAE (mm) and volume relative error (%).

Gate (`tests/step10`):
- Overfit: Dice ≥ 0.90 on the 8 training nodules.
- Validation mean Dice ≥ 0.70 for the published model.
- With crops shifted 5 mm off-centre, validation Dice drops by no more than 0.10.
- The three-run comparison table (Dice, diameter MAE, volume error per recipe) is in `docs/EVALUATION.md`.
- Phantom: predicted masks for the 8 mm and 12 mm spheres give `diameter_mean_mm` within 1.5 mm of truth.
- Published and loadable through `load_weights("segmenter")` as in step 09.

---

## Step 11 — Classifier

Goal: solidity and calcification predictions, with the feature-map size Grad-CAM needs.

Read first: `ARCHITECTURE.md` §3.3, §5.3.

Do: same pattern as step 10 — overfit test, three-recipe comparison, full run, publish. Use class weights from training-split counts and a balanced sampler. Choose the calcification threshold on validation and store it in the manifest.

Functions:
- `models/classifier.build_classifier(arch_args) -> model` — forward returns one tensor `(B, 4)`.
- `models/classifier.split_outputs(logits) -> (solidity_probs (B,3), calc_prob (B,))`.
- `train/classifier.masked_loss(logits, solidity, calc, weights, lam) -> loss` — ignores missing labels.
- `train/classifier.py` CLI as in step 10.
- `eval/cls_metrics.evaluate_classifier(model, split) -> dict` — macro-F1, per-class precision and recall, confusion matrix, calcification AUROC, sensitivity, specificity, calibration error.

Gate (`tests/step11`):
- With a 64³ input, the `layer4` output is 8×8×8 (assert on shapes).
- `masked_loss` with all labels missing returns 0 and no NaN; with one label present, gradients are non-zero.
- Overfit: 100 % training accuracy on 16 nodules that include all four positive kinds.
- Validation solidity macro-F1 ≥ 0.50 and calcification AUROC ≥ 0.85.
- The confusion matrix and the three-recipe comparison are in `docs/EVALUATION.md`.
- Phantom: the calcified sphere gets a higher calcification probability than the solid sphere; the ground-glass sphere's most likely class is not `solid`. (Record, do not fail, if the phantom looks too artificial for the model; note it.)
- Published and loadable through `load_weights("classifier")`.

---

## Step 12 — Grad-CAM

Goal: one heat volume per target per nodule, with a number that says whether it points at the nodule.

Read first: `ARCHITECTURE.md` §3.4.

Functions (`src/lungscope/explain/gradcam.py`):
- `compute_gradcam(model, classifier_input, target_index) -> cam (64,64,64) float32 in 0..1` — target 0 ggo, 1 part_solid, 2 solid, 3 calcification. Runs with gradients on and AMP off; leaves the model in eval mode.
- `compute_all_cams(model, classifier_input) -> dict[str, cam]`.
- `cam_inside_mask_ratio(cam, mask, spacing, dilate_mm=3) -> float`.

Gate (`tests/step12`):
- Each cam has shape (64,64,64), is finite, lies in 0..1 and is not constant.
- Cams for two different targets on the same nodule are not identical.
- A model with randomly re-initialised weights gives a clearly different cam from the trained model on the same input (correlation below 0.9). This shows the map depends on the trained weights.
- On 100 validation nodules, report the median `cam_inside_mask_ratio` for the predicted class and the share of nodules where the cam peak lies within 10 mm of the nodule centre. Write both in `docs/EVALUATION.md`. If the share is below 0.5, write it under Known issues; the step still passes.

---

## Step 13 — Full pipeline and end-to-end evaluation

Goal: one call from scan to results, and the only test-set report.

Do:
1. Write `analyze_scan`. Check it on the phantom and on 5 validation scans.
2. Evaluate end to end on validation. Fix problems there.
3. Only then: one run on the test split, with `allow_test=True`, written to `docs/EVALUATION.md` under "Test (final)". No changes to models or thresholds after this run.

Functions (`src/lungscope/pipeline/infer.py`, `eval/end_to_end.py`):
- `infer.Pipeline.load() -> Pipeline` — loads the three active weights once.
- `infer.Pipeline.analyze_scan(path, out_dir, progress=None) -> Result` — load, detect, NMS, drop detections outside the lung mask, crop, segment, measure, classify, Grad-CAM, map back to the source scan's LPS. Writes `result.json` (the schema in `ARCHITECTURE.md` §1) and per nodule `ct.npz, mask.npz, cam_<target>.npz`. An empty segmentation keeps the detection with `measurement: null` and a quality flag. `progress` is called with the stage name.
- `end_to_end.evaluate_pipeline(split) -> dict` — detection FROC; for matched nodules: centre error, diameter MAE, volume error, solidity macro-F1, calcification sensitivity/specificity; counts of the four failure kinds (missed, false detection, measurement error, characterisation error); results by size group (< 6 mm, 6–10 mm, > 10 mm).

Gate (`tests/step13`):
- Phantom: `result.json` validates against the schema; 8 mm and 12 mm spheres found with position within 2 mm and `diameter_mean_mm` within 1.5 mm of truth.
- The same phantom as DICOM and as `.mhd` gives the same nodule list (positions within 0.5 mm).
- Validation end-to-end numbers are in `docs/EVALUATION.md`, including the failure-kind counts.
- The test section exists, was produced by exactly one run, and the commit that adds it changes no model, threshold or config file.
- A scan with no nodules returns an empty list without error.

---

## Step 14 — Backend

Goal: the API in `ARCHITECTURE.md` §8, loading only from `model_weights/`.

Functions (`backend/`):
- `app.create_app() -> FastAPI` — routes from §8; serves `frontend/index.html` at `/`; optional bearer token.
- `jobs.JobQueue` — `submit(scan_id) -> job_id`, `status(job_id) -> dict`; one worker thread; one job at a time.
- `jobs.safe_extract(zip_path, dest, max_bytes, max_files)` — rejects absolute paths, `..`, symlinks, oversize.
- `render.slice_png(nodule_dir, plane, index, layer, target, opacity) -> bytes` — CT in grey (window −1000..400); `mask` layer draws the outline; `cam` layer blends a heat colour map.

Run command: `uvicorn backend.app:create_app --factory --host 0.0.0.0 --port 8000`.

Gate (`tests/step14`, using FastAPI's test client and the phantom):
- `/api/health` returns the three active weight versions.
- Upload phantom as a DICOM zip and as `.mhd`+`.raw`; start inference; poll until `done`; `/nodules` returns at least the 8 mm and 12 mm spheres.
- `/slice` returns a valid PNG for each of ct, mask, cam; the cam PNG differs between two targets.
- A zip containing `../evil.txt` is rejected with 400 and writes nothing outside `storage/`.
- A `.jpg` upload is rejected with a clear message.
- With `LUNGSCOPE_API_TOKEN` set, a request without the token gets 401.
- Server logs for the test contain no patient name or patient ID.

---

## Step 15 — Frontend

Goal: the reference dashboard, driven by real results, with the Grad-CAM Analysis Board where the CT viewer was.

Read first: `ARCHITECTURE.md` §9, then `frontend/reference/dashboard_demo.html` (if it is missing, stop and ask the human for it).

Do: copy the reference to `frontend/index.html` and change only what §9 lists. Keep class names, tab ids and wording where they still apply. All fetch calls go through one small `api()` helper that adds the bearer token if one was entered.

JavaScript functions to have (names matter; later sessions look for them):
- `api(path, options)` — fetch wrapper, JSON or blob.
- `uploadScan(files)` → `startInference(scanId)` → `pollJob(jobId)` → `loadNodules(scanId)`.
- `renderStats()`, `renderNodule()`, `renderFleischner()`, `renderVerify()`, `renderReport()` — as in the reference, reading from the loaded nodule list.
- `renderBoard()` — draws the three panes for the current nodule, target, plane, slice and opacity; `setTarget()`, `setPlane()`, `setSlice()`.
- `loadDemo()` — used for `?demo=1`.

Gate:
- `tests/step15`: `index.html` has no `http://` or `https://` resource reference (no CDN); contains the function names above; contains the strings "Grad-CAM Analysis Board" and "NOT FOR CLINICAL USE".
- Manual check by the human, through the SSH tunnel described in `JARVIS.md`, written into the gate log with yes/no for each line: page opens at `http://localhost:8000/`; phantom upload reaches "done"; nodule selector lists the findings; the three panes show the same slice; the slider and mouse wheel change the slice; switching target changes the heat map; opacity slider works; the Fleischner tab shows no recommendation; the report tab prints; `?demo=1` works with the backend stopped; layout holds at 800 px width.
- Ask the human to compare the page with the reference and write their answer in the gate log. The step passes only with the human's yes.

---

## Step 16 — Standalone bundle, README

Goal: prove that weights + backend + frontend work on their own, and finish the documentation.

Do:
1. Write `scripts/bundle_check.py`, run on the instance: copies only `src/`, `backend/`, `frontend/`, `model_weights/`, `pyproject.toml`, `requirements.txt` to `/home/bundle_check/`; creates a fresh venv there (system site packages for torch) and installs `requirements.txt`; points every `LUNGSCOPE_*` directory at new empty folders under `/home/bundle_check/`; starts the server; uploads a newly generated phantom (different seed and sphere positions) and one real validation scan copied in as an upload; checks that results come back. It also fails if any file in `src/` or `backend/` contains `/home/jl_fs`.
2. Finish `README.md`: what it is and is not; requirements; setup; how to get the weights (LFS pull); how to install on a plain machine (install torch for your platform, then `pip install -r requirements.txt`, set `PYTHONPATH=src`); how to run the server; how to analyse a scan; how to retrain each model; where the data goes; the doc map (`START.md`, `MODEL.md`, `STEPS.md`, `ARCHITECTURE.md`, `ENVIRONMENT.md`, `docs/`); the not-for-clinical-use statement; dataset credits and licences.
3. Run `detect-secrets scan` over the whole history-free tree and `git ls-files` checks once more.

Gate (`tests/step16`):
- `scripts/bundle_check.py`, run through `jl run`, prints `BUNDLE OK`.
- `jl list` shows no running instance left by this build; the filesystem is kept until the human decides.
- `git ls-files` has no file under `data/`, `runs/`, `storage/`, no `.env`, and no file over 5 MB outside `model_weights/`.
- `detect-secrets` reports nothing new against the baseline.
- Every row of the Model weights table in `MODEL.md` matches `MANIFEST.json`.
- The README's run commands are the ones `bundle_check.py` executed.

Record: set `Status: DONE` for version 1.

---

## After version 1 (only when the human asks)

Each of these follows the same pattern: tiny run, gate, record, commit.

- Step 17 — Tuning: Optuna (TPE) on validation only, per model; grouped cross-validation on train+val if compute allows. Gate: tuned model beats the published one on validation by more than run-to-run noise (measure the noise with 3 seeds first).
- Step 18 — Speed: AMP inference, ROI batching, then ONNX/TensorRT. Gate: validation metrics within 0.01 of the unoptimised model.
- Step 19 — External test: LNDb through the same pipeline; report only.
- Step 20 — Monitoring: log input geometry and score distributions per scan, drift report against training distributions, review queue for low-confidence or failed scans.
- Step 21 — Retraining loop: add newly labelled cases to training only, keep the old test set as a fixed regression suite, publish as a new weight version, keep the old one for rollback.
