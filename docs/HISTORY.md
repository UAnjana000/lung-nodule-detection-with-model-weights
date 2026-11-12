# HISTORY.md — log moved out of MODEL.md

Append-only. MODEL.md is the live session memory. This file keeps the play-by-play that used to live there.

## Snapshot moved 2026-11-12 (Colab handover, Phase 0)

The text below is MODEL.md as it stood at commit ee9bca0, before the Colab handover rewrote the live file. Balances and machine ids in it are historical. The measured balances for this handover are in MODEL.md.

# MODEL.md — current state of the build

This file is the single source of truth for what exists right now. Any model starting work reads this instead of reading the repository. Update it at the end of every step. Keep it under 300 lines; move old log entries to `docs/HISTORY.md` when it grows.

## Status

- Current step: **06 — code complete and caches rebuilt; gate at 31/34 passing**
- State: **everything stopped.** Instance `571681` is **Paused at ₹0.00/hr**; no local processes.
- Last passed gate: step 05
- Last commit: `0e63334`
- Blocker: none, but see "Three open gate items" below.

## Resume here (2026-11-12, 08:55 IST)

Everything was stopped on request. **Nothing is running and nothing is billing.**

```
python scripts/idle_guard.py ensure          # resume, ~16 s
python scripts/idle_guard.py gate 06         # then re-pause
python scripts/idle_guard.py pause
```

`jl run` (the full-tree rsync upload) failed twice with `Connection reset` / `scp: Connection
closed` on 2026-11-12. `idle_guard.py exec --upload` also failed once. Use `--upload` in
`idle_guard.py exec` for individual files; if the tree sync keeps failing, upload only
`tests/` and `src/` rather than the repo root.

## Three open gate items

The last full gate run was **31 passed, 3 failed**. Two are fixed but unverified, one is
environmental:

1. **`test_cached_nodules_have_the_promised_shape_and_volume`** (local) and
   **`test_cached_nodule_masks_keep_their_volume`** (remote) — both now use the measured bound
   (10 % of volume plus twelve cache voxels) and assert the population median separately. Local
   passes 16/16. The remote half has not been re-run since the change.
2. **`test_detector_boxes_hold_luna16_nodule_centres`** — the unit mismatch is fixed (the box is
   mapped through the reloaded NIfTI's own affine; world mm compared with world mm). Not re-run.

## What step 06 actually cost to get right

Four real bugs, each invisible to a shape check and each found only by mapping data back to
world millimetres:

1. **Mask crop geometry dropped the axis flip.** `_mask_scan` used
   `affine[:3,:3] @ diag(1/spacing[::-1])`, which omits the `(z,y,x) -> (x,y,z)` FLIP. The cube
   centre still measured 0.00 mm off, so the bug hid; but a 128-voxel cube reported 573,440 mask
   voxels and masks sat 46.5 mm off centre. Fixed by reading the stored `direction`/`origin_xyz`.
2. **One mask per series, not per nodule.** `build_cache` took `mask_path` from `group.iloc[0]`
   and cropped it for every nodule in that series. 579 series hold 2,348 nodules with distinct
   masks, so **802 of 2,389 cubes were empty**. Fixed; verified on the largest series (23
   nodules): 0 empty, 23 distinct.
3. **The detector NIfTI was stored `(S,P,L)`, not RAS.** Geometrically valid, wrong orientation
   for the bundle's `Orientationd(axcodes="RAS")`. `_write_nifti` now reorients via
   `nib.as_closest_canonical` and returns the affine it wrote; `boxes_for_series` places boxes
   against that. Verified `axcodes == ('R','A','S')`.
4. **`crop_at` accepted `is_mask` and dropped it**, so masks were linearly interpolated like
   images. A mask one slice thick on a sub-mm grid vanished completely -- the last 2 of 2,389
   empty cubes. Now `order=0` and `cval=0` for masks.

Then one deliberate exclusion: **1 annotation of 2,647** (nodule `..._5078`) is a 0.625 mm-thick
single slice that no 1 mm grid can represent. `build_cache` skips it, names it, and counts it,
rather than writing a zero cube that a Dice loss would read as a perfect negative.

## Volume error is a physical floor, not a defect

Measured over all 2,388 cubes (`scripts/probe_volume_by_thickness.py`):

| Group | median | p90 | max |
| --- | --- | --- | --- |
| all | 3.8 % | 15.6 % | 71 % |
| masks >= 3 mm thick | 3.4 % | — | 39.8 % |
| masks < 1.5 mm thick | 53.6 % | — | 71 % |

A hard binary mask resampled to a different slice spacing moves its boundary in whole voxels, so
the error is a few *absolute* mm³; small and thin lesions feel that as tens of percent. Nearest
was measured against linear-then-threshold-at-0.5 over 400 nodules and was better (median 4.0 %
both, max 0.68 vs 1.00), so there is no better binary rule to switch to. Five thresholds were
guessed before this was measured — the lesson is to measure the distribution first.

## Cache contents (measured on the instance)

```
nodule cache  : 2,388 files, 6.19 GB   train 1976/1976, val 412/413 (+1 unrepresentable)
detector cache:   857 volumes, 60.63 GB train 706/709,  val 151/154  (6 series unreadable)
```

The 6 uncached detector series are all `readable=False` in `manifests/scans.parquet` — duplicated
slice positions or a gap in the stack — so the cache agrees with the manifest exactly.

## Steps 07 and 08 are already green locally

Step 07 (measurement engine, `src/lungscope/measure/geometry.py`) and step 08 (augmentation plus
augmented-data XML, `configs/augment.yaml`, `src/lungscope/augment/`) are implemented with local
gates passing: **74 passed, 7 skipped** across steps 06–08. The skips are MONAI (the
remote venv has it) and the pylidc/original-XML comparison. `tests/step08/remote/` holds the 4
tests that need the instance.

### Fixed: `_affine_of(roi)` flipped the wrong axis

`io/geometry.py:_affine_of(roi)` reversed the spacing (`spacing_xyz[::-1]`) instead of applying
`FLIP_ZYX_TO_XYZ`, while `Scan.affine` did it correctly. The two disagreed for anisotropic voxels:
a ROI z-index step moved **2.5 mm along world x** instead of z. It was invisible because every
existing fixture had its mask centroid on the grid diagonal, so the swap cancelled.

The step 07 agent found it and recorded it as an `xfail(strict=True)` rather than editing shared
geometry. Fixed and the marker removed, so the off-centre ROI-vs-Scan test is now a live
regression guard. **This is exactly the class of silent geometry bug `ARCHITECTURE.md` section 4
exists to prevent**, and it is the third one found in this codebase after the mask-affine and
NIfTI-orientation bugs — all three were invisible to a plausible-looking volume.

### Fixed: `stop_remote.py` bypassed the idle guard

It called `jl exec` directly, leaving an instance able to bill after the work finished. It now
goes through `scripts/idle_guard.py exec`, which pauses on the way out even on failure.

### Test hygiene: data-mount tests skip instead of failing

`tests/step05/local` reads `data/`; a workstation with no data mount reported 2 errors
(`FileNotFoundError`) that said nothing about the splits. They now skip like their siblings.
Both configurations are green: **233 passed, 7 skipped** with the `data/work/` mirror exported as
`LUNGSCOPE_DATA_DIR`, and **229 passed, 11 skipped** without it.

## Next action

1. `gate 06`, then tag `step-06-pass`
2. `gate 07`, `gate 08` (neither needs a GPU)
3. record the final cache and augmented-set sizes in MODEL.md, commit, tag

**Every remote operation goes through `scripts/idle_guard.py` — the instance is paused by
default.** It bills ₹41.31/hr while Running and the 600 GB filesystem cannot move to a CPU VM,
so it is held only for the seconds or minutes a command runs:

| Need | Command |
| --- | --- |
| a step gate | `python scripts/idle_guard.py gate 04` |
| a long job | `python scripts/idle_guard.py job <module> <args>` |
| one quick command | `python scripts/idle_guard.py exec "<shell command>"` |

A bare `jl exec` or `jl resume` is not allowed. Verified end to end on 2026-11-10:
`idle_guard.py exec "hostname"` printed `resumed 570208` → `jl-570081` → `paused 570208`, and
`jl list` then showed `status Paused, cost 0.0`.

The human set the cap at **₹500** and approved working through step 09 before reporting back.
The account balance measured on 2026-11-11 is **₹580.91** (`jl status --json`, field
`balance.balance`; the ₹500 is the budget cap, not the wallet). The instance is **Paused at
₹0.00/hr**. Step 03 cost ~3 h of L4 wall time for downloads and two manifest builds (each opens
all 1,107 scans, 15-19 min) — the largest non-GPU cost in the plan, and mostly paid because the
GPU was left up instead of parked. Step 04 was ~55 min of instance time, almost all of it the
12-minute remote gate plus the nodule/mask build, and every minute of it ran inside the guard.
Step 05 has cost one wake per file pulled (four in total).

### Earlier blocker, resolved

Step 01 was blocked on "L4 free nowhere" and on an unallocated cap. Both cleared: L4 became
available in IN2, the `lungscope-data` filesystem exists (600 GB, `fs_id` 4499) and the instance
is running. The passphrase-free SSH key exists. Nothing in this section is still blocked.

### Step 02 (complete)

`STEPS.md` allows work ahead of a blocked step only as far as is honest. Step 02 needs no GPU
(numpy, scipy, SimpleITK, pydicom only), so it was implemented early; it now sits after a passed
step 01 and is a normal completed step.


* `src/lungscope/errors.py` — `LungScopeError`, `ScanIOError`, `UnsupportedInput`,
  `BadGeometry`, `ScanReadError`.
* `src/lungscope/io/geometry.py` — `Scan`, `Roi`, `voxel_to_world`, `world_to_voxel`,
  `voxel_to_world_many`, `world_to_voxel_many`, `resample`, `crop_roi`,
  `check_regular_spacing`, `slice_positions_along_normal`.
* `src/lungscope/io/load.py` — `detect_format`, `load_scan` for DICOM folders/zips and
  `.mhd`.
* `scripts/phantom.py` — writes `examples/phantom/` fixtures (DICOM series, `phantom.mhd`,
  `truth.json`).
* `tests/step02/local` — 20 tests, all passing; `tests/step02/remote` is empty (no GPU work).

Three real bugs were found and fixed by writing the gate first:

1. **Axis transposition in the affine.** `direction @ diag(spacing_xyz)` fed a `(z, y, x)`
   index vector straight into an `(x, y, z)` matrix, so a step along the slice axis moved the
   point in `x` by 1.25 mm. Caught by `test_axes_are_not_transposed`; fixed by inserting the
   `FLIP_ZYX_TO_XYZ` permutation. This is the silent class of bug `ARCHITECTURE.md` section 4
   warns about, and it would have corrupted every measurement downstream.
2. **`crop_roi` used cubic interpolation.** `order=3` overshot 10 HU across the phantom's
   hard lung-to-sphere edge (60 HU where the truth is 50). Changed to trilinear `order=1`,
   which cannot overshoot.
3. **`SimpleITK.Image.GetMetaData` throws** when a key is absent rather than returning
   falsy; it also has `HasMetaDataKey`, not `HasMetaData`. Guarded in `_read_sitk_metadata`.

## Blocker detail (historical — resolved 2026-11-10)

Step 01 was blocked on a rupee cap and on L4 being free in no region. Both cleared: the human
set **₹500**, L4 came free in IN2, and the gate now passes on both halves. Kept here only so a
future session can see why steps 02 was built before an instance existed.

1. ~~Budget amount.~~ **Resolved** — ₹500 cap recorded under "Compute".
2. ~~No SSH key.~~ **Resolved** — `~/.ssh/id_ed25519` created passphrase-free and registered as
   `lungscope-windows` (`EDf4K4PX`).
3. ~~L4 unavailable everywhere.~~ **Resolved** — L4 became free in IN2; instance `570081` runs on
   it at ₹41.31/hr rather than the A100 fallback at ₹84.24/hr.

Instance `570081` is running against the attached 600 GB filesystem, so billing is live: the
`cost` shown by `jl list --json` is **₹18.47** and the drawn-down balance is **₹480.07**.

## Open questions for the human

None outstanding. The ₹500 cap and the L4 choice are settled and recorded under "Compute".

### Cost arithmetic (planning basis)

A 600 GB filesystem plus an L4 at ₹41.31/hr drawn from a ₹500 balance is roughly 11.6 GPU-hours
minus the filesystem's standing cost. The full pipeline (downloads, caches, three training runs)
is a multi-hour job per `JARVIS.md` "Storage budget", so ₹500 does not fund an end-to-end build;
it funds the gated steps through step 09, which is the scope the human asked for.

## Environment

- Repo root (absolute path): `D:\Opto 2\Part 2\files\files\lungscope\lungscope`
- Remote repo: `/home/lungscope`; venv `/home/lungscope/.venv`
- Local machine: Windows 10.0.26200; git 2.49, git-lfs 3.6.1, jl 0.2.19 (authenticated), uv/uvx
- Python version: **3.10.20** (instance venv `/home/lungscope/.venv`)
- torch: **2.11.0+cu130**; CUDA (built) 13.0; GPU **NVIDIA L4**, 22.0 GiB usable (23034 MiB per
  nvidia-smi), compute capability 8.9, driver 595.58.03
- Host: Linux 6.8.0-110-generic x86_64 (glibc 2.35), 256 CPUs
- Free disk: `/home/lungscope` **97.8 GB free of 99.9 GB (98%)**; `/home/jl_fs` **600.0 GB free
  of 600.0 GB (100%)**
- Measured with `scripts/remote_envfacts.py` on `570081`, 2026-11-10:
  `jl exec 570081 bash -c "cd /home/lungscope && .venv/bin/python scripts/remote_envfacts.py"`
- Secrets: in `.env` (never committed). Names only, never values: `HF_TOKEN`, `WANDB_API_KEY`,
  `LUNGSCOPE_API_TOKEN`. Read through `lungscope.settings.get_settings()`; `repr()` shows `***`.

## Compute (Jarvis Labs, see JARVIS.md)

- Budget set by human (total GPU hours or amount): **₹500 cap** (decided 2026-08-13)
- **Cost policy: the instance runs only while a command is executing on it.** Every operation
  goes through `scripts/idle_guard.py` (`exec` for one shell command, `gate NN`, `job`, `guard`),
  which resumes it, runs, and pauses it in a `finally`. A bare `jl exec`/`jl resume` is
  forbidden. Reason: on 2026-11-10 raw `jl exec` kept the instance up all session, and each wake
  returned a *new* machine_id (`570081` → `570199` → `570201` → `570202` → `570206` → `570208`)
  billing a ~₹0.73 minimum per wake for commands that took a second.
- Balance: **₹480.07** (`jl status --json`, 2026-11-10). At L4's ₹41.31/hr that is 11.6 GPU-hours.
- Spend on step 03: downloads (~150 GB) plus two full manifest builds (1,126 s and 899 s), the
  second only because the reader gained lossless de-duplication. Both builds are CPU work; the
  L4 was idle throughout, which is exactly what the guard now prevents.
- Region: IN2
- SSH key: `lungscope-windows`, key_id `EDf4K4PX`, ed25519, passphrase-free, fingerprint
  `SHA256:ERt2QLCaj79Qf2nKszeXNFWvFmf2vN6VToDvXy3w8Iw`. Registered 2026-08-13.
- Filesystem: name `lungscope-data`, **fs_id 4499**, **600 GB**, region IN2, mounted at
  `/home/jl_fs`. Created straight at 600 GB: the "create at 50 GB, grow later" plan costs the
  same in the end, and `jl filesystem edit` can return a new fs_id that would have to be
  re-attached mid-build. Free GB: see below.
- Instance: `machine_id` **570208**, GPU L4 (24 GB, 28 cores, 124 GB RAM), template `pytorch`,
  storage 100 GB, state **Paused**, `fs_id` 4499 attached. Public IP 217.18.55.33.
  Remote repo `/home/lungscope`; venv `/home/lungscope/.venv` (Python 3.10.20, torch 2.11.0+cu130).
  **The id changes on every resume** — read it from the guard output, never reuse an old one.
  Ids seen so far: 570081, 570199, 570201, 570202, 570206, 570208.

### GPU availability, all regions (`jl gpus --json`, 2026-08-13)

`price_per_hour` is INR per GPU-hour, copied verbatim from the command.

| GPU | Region | Workload | Free | Effective free | Spot free | ₹/hr | Spot ₹/hr |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A30 | IN2 | container | 0 | 0 | 0 | 38.88 | — |
| **L4** | **IN2** | **vm** | **0** | **0** | **0** | **41.31** | 27.54 |
| **L4** | **IN2** | **container** | **0** | **0** | **0** | **41.31** | 27.54 |
| A100 | IN2 | container | 1 | 1 | 1 | 84.24 | — |
| A100-80GB | IN2 | container | 2 | 2 | 2 | 140.94 | — |
| RTX-PRO6000 | IN1 | vm | 0 | 0 | 0 | 207.36 | — |
| RTX-PRO6000 | IN1 | container | 1 | 1 | 1 | 207.36 | — |
| H100 | IN2 | vm | 4 | 6 | 4 | 330.48 | — |
| H100 | IN2 | container | 0 | 0 | 0 | 330.48 | — |
| H200 | IN2 | container | 3 | 5 | 3 | 434.97 | — |
| H200 | IN2 | vm | 8 | 8 | 8 | 434.97 | — |

**L4 is unavailable everywhere, not just IN2.** IN1 does not offer L4 at all (the IN1 row is
RTX-PRO6000 only), and in IN2 both the `vm` and the `container` rows report
`num_free_devices: 0`, `effective_num_free_devices: 0`, `spot_num_free_devices: 0`. Waiting for
L4 and using a different GPU are therefore the only two options; "try another region" is not one.
- Local repo folder name must be `lungscope`. Remote repo path: /home/lungscope    Remote venv: /home/lungscope/.venv
- Remote data dir: /home/jl_fs/data    Runs: /home/jl_fs/runs    Weights staging: /home/jl_fs/model_weights_staging

## Active jobs

**Nothing is running. The instance is Paused at ₹0.00/hr** (`jl list --json`, 2026-11-10).

Long-running processes a new session must know about. One line each: what, `run_id`, machine_id, command, started, estimated GPU hours, how to resume if it died.

| What | Where | Command | State |
| --- | --- | --- | --- |
| LIDC-IDRI download | `/home/jl_fs/lidc_download.log` | `idle_guard.py exec "…download_lidc.py"` | **complete**, 1,018/1,018 series |
| LUNA16 download | `/home/jl_fs/luna16_download.log` | `idle_guard.py exec "…download_luna16.py"` | **complete**, all 5 assets MD5-verified |
| Manifest build | `/home/jl_fs/manifest_rebuild.log` | `idle_guard.py job lungscope.data.build_manifest` | **complete**, 1,107 rows, 8 unreadable |

Both download jobs were network-only (the GPU sat idle), and both are idempotent, so re-running
the same command after a pause resumes rather than restarts.

## Data status

| Dataset | Location | State | Count | Notes |
| --- | --- | --- | --- | --- |
| LIDC-IDRI CT | `/home/jl_fs/data/raw/lidc_idri` | **downloaded** | **1,018 series, 1,010 patients** | layout `LIDC-IDRI-0001/<study>/<series>/*.dcm`, what pylidc expects |
| LUNA16 CSVs | `/home/jl_fs/data/raw/luna16` | downloaded | `annotations.csv` 1,186 rows / 601 series; `candidates.csv` 551,065 rows / **888** series | 601 = series with a nodule >= 3 mm; 888 = every scan |
| LUNA16 `subset0` | `/home/jl_fs/data/raw/luna16/images/subset0` | **downloaded and unpacked** | **89 `.mhd` + 89 `.raw`** (12 GB) | 89 scans, 67 of them annotated (fold 0 validation) |
| LUNA16 `seg-lungs-LUNA16.zip` | `/home/jl_fs/data/raw/luna16/seg_lungs` | downloaded and unpacked | 1,776 files | lung masks for `subset0` |
| LUNA16 split JSONs | `/home/jl_fs/data/raw/luna16/splits/LUNA16_datasplit` | downloaded | 33 files, three variants (`/`, `dicom_original/`, `mhd_original/`) | `mhd_original` is the one used |
| LIDC annotations | `pylidc.sqlite` inside the `pylidc` package | **already present, no download needed** | **1,018 scans, 6,859 annotations, 41,406 contours, 243,945 z-values** | `scripts/probe_pylidc_db.py`; this is the annotation source for steps 04-05, so no TCIA XML archive is fetched |
| MONAI bundle | `/home/jl_fs/data/bundles/lung_nodule_ct_detection` | downloaded | 6 configs, `model.pt` 83.7 MB, verified MD5 `b2e732a7...` | weight URL + MD5 from the bundle's own `large_files.yml` |
| `bundle_train_series.txt` | `/home/jl_fs/data/manifests/` | written | **534** series (fold 0 training), 0 overlap with the 67 held-out | see "Known issues" for why this is not ~800 |
| Scan manifest | `/home/jl_fs/data/manifests/scans.parquet` | **built** | **1,107 rows** = 1,018 LIDC series + 89 LUNA16 volumes | 1,126 s to build (opens every scan); **8 unreadable**, all LIDC |
| LNDb (optional) | — | not downloaded | | optional external test only, never required |
| Phantom fixture | `data/fixtures/phantom` | built by step 02 | | synthetic, used by the step 02 gate |
| Nodule table | `data/nodules.parquet` (repo) | **built** | **2,647 nodules** over 878 annotated series / 870 patients | 3,240 s to build; schema per `ARCHITECTURE.md` §5.3, labels resolve to `None` when no reader gave a rating |
| Consensus masks | `data/processed/masks/<nodule_uid>.npz` | **built** | one `.npz` per nodule (50% consensus + affine) | 1,387 nodules (52.4%) have >= 3 readers, the LUNA16 positive rule |
| EDA report | `docs/EDA.md` | **generated** | | produced only by `lungscope.data.eda` from the two parquet files; the gate checks its figures against the tables |
| Splits | `splits/{train,val,test}.csv` | **frozen** | **706 / 152 / 152 patients** | committed, read-only after step 05; see the step 05 plan for group arithmetic |
| Split bundle list | `<data>/manifests/bundle_train_series.txt` | present | 534 series → 533 patients | the exclusion that makes the test split honest |

### Disk measured on the instance

| Path | Size |
| --- | --- |
| `data/raw/lidc_idri` | 125.4 GB |
| `data/raw/luna16` | 24.2 GB (12 GB images + 6.8 GB `subset0.zip` kept + masks) |
| `data/bundles` | 84 MB |
| filesystem total used | 150 GB of 600 GB |

## Model weights

One row per published weight file in `model_weights/`. Copied from `model_weights/MANIFEST.json`.

| Model | Version | File | sha256 (first 12) | Trained on | Val metric | Step |
| --- | --- | --- | --- | --- | --- | --- |
| detector | | | | | | |
| segmenter | | | | | | |
| classifier | | | | | | |

## Function map

What every public piece does, and where it lives. Index arithmetic with voxel spacing or origin
belongs in `src/lungio/`-style modules only (see `ARCHITECTURE.md` §4).

| File | Function / class | What it does | Step |
| --- | --- | --- | --- |
| `scripts/precommit_guard.py` | `main(argv)` | CLI: checks the staged set (or `--paths`), prints `GUARD OK` or fails | 00 |
| `scripts/precommit_guard.py` | `check(paths, root)` | Applies the five rules to a path list; returns `Violation`s | 00 |
| `scripts/precommit_guard.py` | `staged_paths(root)` | `git diff --cached --name-only`, normalised to forward slashes | 00 |
| `scripts/precommit_guard.py` | `is_secret_path(path)` | Matches the secret block of `.gitignore`, minus `.env.example` | 00 |
| `scripts/precommit_guard.py` | `has_data_extension(path)` | `.dcm .mhd .raw .zraw .nii[.gz] .npy .npz .h5 .xml .zip` | 00 |
| `scripts/precommit_guard.py` | `scan_text(path)` | Returns which credential rules fire, never the value | 00 |
| `scripts/precommit_guard.py` | `is_prose(path)` | Markdown is exempt from the credential-shape scan (it quotes the rules) | 00 |
| `src/lungscope/settings.py` | `Settings` | BaseSettings over `.env`; secrets are `SecretStr`; `data_dir`/`storage_dir`/`runs_dir`/`weights_dir`/`splits_dir` resolved | 01 |
| `src/lungscope/settings.py` | `Settings._blank_to_none` | An empty `.env` line becomes `None`, not `Path('.')` | 01 |
| `src/lungscope/settings.py` | `Settings.__repr__` | Redacted view; secret values never appear | 01 |
| `src/lungscope/settings.py` | `get_settings()` / `reload_settings()` | Cached singleton; reload clears the cache | 01 |
| `src/lungscope/io/load.py` | `load_scan(path)` | DICOM folder/zip or `.mhd` → `Scan`; applies rescale once, orders slices by position | 02 |
| `src/lungscope/io/load.py` | `_drop_exact_duplicate_slices(...)` | Removes a plane that repeats another's position **and** pixels; anything else still raises | 03 |
| `src/lungscope/data/manifest.py` | `build_manifest(...)` | One row per scan over both datasets; `readable`/`error` carry failures instead of dropping them | 03 |
| `src/lungscope/data/manifest.py` | `match_luna_to_lidc(manifest)` | Joins LUNA16 to LIDC on `series_uid`, adding `patient_id` and a `conclusion` | 03 |
| `src/lungscope/data/manifest.py` | `merge_luna_annotations(manifest, annotations)` | Attaches `n_annotations` per series from `annotations.csv` | 03 |
| `src/lungscope/data/manifest.py` | `compare_luna_to_lidc(luna_header, lidc_folder)` | Same shape and centre voxel within 1 mm across containers | 03 |
| `src/lungscope/data/manifest.py` | `save_manifest` / `load_manifest` | Parquet round trip under `data/manifests/scans.parquet` | 03 |
| `scripts/report_manifest.py` | `main(argv)` | Prints the Data status tables, geometry summary and unreadable list | 03 |
| `scripts/probe_unreadable.py` | `describe(folder)` | Classifies a rejected series: repeated positions vs gap, and whether duplicates are pixel-identical | 03 |
| `scripts/probe_grid_repair.py` | `classify(folder)` / `verdict(info)` | Decides repairable vs must-exclude from slot count and `InstanceNumber` order | 03 |
| `scripts/probe_unreadable_nodules.py` | `main(argv)` | Which rejected series carry LIDC annotations, i.e. how many nodules an exclusion costs | 03 |
| `scripts/idle_guard.py` | `guard` / `job` / `exec` / `pull` / `gate` | Run something and pause in a `finally`, so the GPU never bills between commands | 01 |
| `scripts/idle_guard.py` | `pause` / `ensure` / `status` / `watch` | Park it, wake it (printing the possibly-new id), or park it when it goes idle | 01 |
| `scripts/idle_guard.py` | `wait_for_steady` | Blocks out the `Pausing`/`Resuming` transitions, which resume and pause both refuse | 04 |
| `src/lungscope/data/lidc.py` | `load_annotations(sqlite)` | Queries `pylidc.sqlite` directly; the package's own mask helpers break under NumPy 2 | 04 |
| `src/lungscope/data/lidc.py` | `parse_coords` | XML contour pairs are `(x, y)` = `(col, row)`; swaps to `(row, col)` for indexing | 04 |
| `src/lungscope/data/lidc.py` | `SliceGrid` | Maps `image_z_position` (mm) to a slice index through the scan's geometry | 04 |
| `src/lungscope/data/lidc.py` | `cluster_nodules` | Groups annotations that overlap spatially into one nodule | 04 |
| `src/lungscope/data/lidc.py` | `consensus_mask` | 50% consensus of the reader masks, per voxel | 04 |
| `src/lungscope/data/lidc.py` | `reader_mask` | Rasterises one reader's contours onto the scan grid with `skimage.draw.polygon` | 04 |
| `src/lungscope/data/lidc.py` | `mask_measures` | Equivalent-sphere diameter and volume from a mask | 04 |
| `src/lungscope/data/lidc.py` | `resolve_labels` | Ratings → `solidity`/`calcification`; a missing rating stays `None` | 04 |
| `src/lungscope/data/lidc.py` | `build_nodule_rows` | The per-nodule row builder the CLI wraps | 04 |
| `src/lungscope/data/luna.py` | `load_luna_annotations` | `annotations.csv` → `center_xyz_mm` per row | 04 |
| `src/lungscope/data/luna.py` | `match_centres_to_masks` / `match_many` | KD-tree over **all** mask voxels (surface-only under-matches badly) | 04 |
| `src/lungscope/data/build_nodules.py` | `build_nodule_table` | Writes `nodules.parquet` and every consensus `.npz` | 04 |
| `src/lungscope/data/eda.py` | `build_report` | Writes `docs/EDA.md` from the two parquet files only | 04 |
| `scripts/fetch_eda.py` | `main(argv)` | Pulls both tables via the guard and rebuilds the report locally | 04 |
| `scripts/remote_env.sh` | (sourced) | Exports the four remote dirs and `PYTHONPATH`; rewrites `~/.pylidcrc`; ensures dirs | 01 |
| `scripts/run_gate.sh` | (on instance) | Runs `pytest tests/stepNN/{local,remote}` inside the venv | 01 |
| `scripts/remote_job.sh` | (on instance) | `python -m <module> <args>` with the remote env sourced | 01 |
| `scripts/remote_test.sh` | (workstation) | `jl run . --script scripts/run_gate.sh`, polls `jl run logs`, prints the tail | 01 |
| `src/lungscope/errors.py` | `LungScopeError`, `ScanIOError`, `UnsupportedInput`, `BadGeometry`, `ScanReadError` | The deliberate exception types | 02 |
| `src/lungscope/io/geometry.py` | `Scan` | Frozen volume + geometry; `.affine` is the `4x4` `(z,y,x)`→`(x,y,z)` map | 02 |
| `src/lungscope/io/geometry.py` | `Roi` | Crop that remembers its own origin and centre | 02 |
| `src/lungscope/io/geometry.py` | `voxel_to_world` / `world_to_voxel` | The **only** index↔millimetre conversion | 02 |
| `src/lungscope/io/geometry.py` | `voxel_to_world_many` / `world_to_voxel_many` | Vectorised forms for `(N, 3)` | 02 |
| `src/lungscope/io/geometry.py` | `resample(scan, spacing, is_mask)` | Linear for images, nearest for masks; extent kept centred | 02 |
| `src/lungscope/io/geometry.py` | `crop_roi(scan, center, size, spacing, pad_hu)` | Trilinear padded cube crop with its own geometry | 02 |
| `src/lungscope/io/geometry.py` | `check_regular_spacing` / `slice_positions_along_normal` | Order slices, reject irregular or duplicate spacing | 02 |
| `src/lungscope/io/load.py` | `detect_format(path)` | `"dicom"` / `"mhd"` / `UnsupportedInput` | 02 |
| `src/lungscope/io/load.py` | `load_scan(path)` | DICOM folder, `.dcm`, `.zip` or `.mhd` → `Scan` | 02 |
| `src/lungscope/io/load.py` | `_read_sitk_metadata` | Safe SimpleITK metadata read (it throws on a missing key) | 02 |
| `scripts/make_phantom.py` | `make_phantom(out)` | Builds `phantom.mhd`, a DICOM series and `truth.json` | 02 |

## Commands that work

Exact commands, copied from a terminal where they succeeded.

- Step 00 gate: `uvx pytest tests/step00/local -q` → `37 passed in 3.75s`
- Guard, staged set: `python scripts/precommit_guard.py` → `GUARD OK`
- Guard, explicit paths (no index touched): `python scripts/precommit_guard.py --paths <paths...>`
- Ignore check, one path: `git check-ignore -q --no-index <path>` (exit 0 = ignored, 1 = tracked)
- Step 01 local gate, on this machine (pydantic is not in the base local env):
  `$env:PYTHONPATH="src"; uvx --with pydantic --with pydantic-settings pytest tests/step01/local -q`
- Settings smoke test:
  `$env:PYTHONPATH="src"; python -c "from lungscope.settings import get_settings; print(get_settings())"`
- Compute inventory: `jl status --json` (balance and resource counts), `jl list --json`,
  `jl filesystem list --json`, `jl ssh-key list --json`, `jl gpus --json` (per-region free GPUs)
- Step 05 local gate, on this machine (no local venv; `uvx` supplies the stack, and the data
  copies pulled into `data/work/` stand in for the mount):
  `$env:PYTHONPATH="src"; $env:LUNGSCOPE_DATA_DIR=(Resolve-Path data\work).Path; uvx --with pandas --with pyarrow --with pydantic --with pydantic-settings --with pytest --with scikit-image --with numpy --with scipy --with lxml --with pydicom --with SimpleITK python -m pytest tests/step05/local -q`
- Steps 00-05 local gates together: the same command with every `tests/stepNN/local` folder
  appended → `159 passed in 19.78s`
- Regenerate the splits (only if they are ever unfrozen):
  `uvx --with pandas --with pyarrow --with pydantic --with pydantic-settings python -m lungscope.data.splits --seed 17`
- Reading `jl ... --json` output on Windows: `Out-File -Encoding utf8` writes a BOM, so
  `json.load` fails with "Unexpected UTF-8 BOM"; decode with `utf-8-sig` first.

## Decisions and deviations

- Step 00: `scripts/precommit_guard.py` exempts Markdown (`.md`, `.rst`) from the credential-shape
  scan only. `STEPS.md` step 00 spells out the guard's own canary (`API_KEY=abcd…`), so a literal
  content scan flagged the specification itself. Path rules still apply to Markdown, and
  `detect-secrets` in `.pre-commit-config.yaml` still covers it. No gate line is weakened: the
  hard-coded-key gate runs on a `.txt` file, which is still scanned.
- Step 00: the gate test builds its canary and its PEM header at runtime, so `test_step00.py` does
  not itself contain a credential-shaped string and can pass through the guard.
- Step 00: `git check-ignore` on the "must not be ignored" list is called with `--no-index`, because
  those paths do not exist yet on a fresh clone and plain `check-ignore` would then return 1 for the
  wrong reason.
- Step 00: `tests/step00/remote/` is empty; step 00 has no GPU work. `JARVIS.md` allows an empty
  folder for a step.
- Step 00: the repo is on Windows and the local gates run through PowerShell and `uvx`.
  `scripts/remote_*.sh` and `run_gate.sh` execute on the Jarvis instance, never locally.
- Step 02: `crop_roi` interpolates trilinearly (`order=1`), not cubically. `order=3` overshot
  the phantom's hard lung→sphere edge by 60 vs 50 HU, failing the gate's own 1.0 mm / 10 %
  phantom floors for a reason that has nothing to do with geometry. Linear interpolation also
  matches how training crops are produced.
- Step 02: the phantom's body and lung ellipsoids are sized (z half-axis 85 mm and 62 mm) so
  the whole phantom fits inside the 198.75 mm z extent and no sphere can be clipped by the
  volume edge. The first attempt placed spheres outside the volume entirely.
- Step 02: the affine is `direction @ diag(spacing_xyz) @ FLIP`, not `direction @
  diag(spacing_xyz)`. `FLIP` permutes `(z, y, x)` into `(x, y, z)`; without it the slice axis
  picks up the in-plane spacing.
- Step 02: `world_to_voxel` returns **fractional** indices by design, so trilinear sampling is
  possible; integer callers round at the call site.


## Known issues

- **Raw `jl exec` leaks the GPU, and it was the single biggest cost mistake so far.** On
  2026-11-10 the instance was woken with bare `jl exec` for inspection commands all session. It
  never returned to Paused, each wake returned a **new `machine_id`**, and each billed a minimum
  of about ₹0.73 for a command that took a second — six ids in one session
  (`570081`, `570199`, `570201`, `570202`, `570206`, `570208`). Two manifest builds (~34 min of
  CPU work) also held the L4 at 0 % GPU. The fix is a guard, not a reminder:
  `scripts/idle_guard.py exec|gate|job|guard` performs resume → run → pause in a `finally`, and
  re-reads the live id before pausing so a resume that changes it cannot leave the old id
  parked while the new one bills. `tests/step01/local/test_idle_policy.py` asserts the guard
  exists, uses `try/finally`, re-reads the id, exposes `exec`, and that no script calls `jl exec`
  directly.

- **Eight LIDC-IDRI series cannot be read as volumes, and three of them carry annotations.**
  `load_scan` rejects 9 of 1,010 series; one of those (22.1.6001.331079...) was a plane copied
  twice and is now repaired losslessly, leaving **8 rejected**. Measured on 2026-11-10 with
  `scripts/probe_slice_defects.py` and `scripts/probe_grid_repair.py`; pylidc reads all 9, so
  the pixels are intact and only the slice geometry is wrong.

  | Patient | Series (tail) | Defect | pylidc nodules |
  | --- | --- | --- | --- |
  | LIDC-IDRI-0085 | `...695175530802` | two *different* slices share one `z` (43.8 HU apart) | 5 |
  | LIDC-IDRI-0146 | `...192919395655` | two *different* slices share one `z` (22.1 HU apart) | 4 |
  | LIDC-IDRI-0418 | `...000339886709` | 5 pairs of different slices share a `z` | 0 |
  | LIDC-IDRI-0979 | `...512355733881` | 5 pairs of different slices share a `z` | 0 |
  | LIDC-IDRI-0123 | `...235112335403` | three 0.5 mm steps where the spacing is 1.25 mm | 2 |
  | LIDC-IDRI-0267 | `...479516271260` | two 0.5 mm steps where the spacing is 2.5 mm | 5 |
  | LIDC-IDRI-0514 | `...512276876255` | one 38 mm gap where the spacing is 2.0 mm (18 slices absent) | 0 |
  | LIDC-IDRI-0672 | `...373304390504` | three 1.25 mm steps where the spacing is 0.625 mm | 4 |

  **Policy, chosen from the measurements rather than convenience.** The only repair applied is
  dropping a plane that repeats another plane's position *and* its pixel data exactly -- that is
  byte-for-byte the same volume, so nothing is lost. Every other defect requires inventing
  geometry: a duplicated position where two different slices compete cannot say which position
  is wrong, and a gap cannot be filled without resampling one image into another. For those,
  `load_scan` keeps raising `BadGeometry` and the series stays `readable=False` in the manifest.

  **Consequence, which is not zero:** 3 of the 8 annotated rejected series carry **16 reader
  annotations** between them, and 1 of the 8 (`...235112335403`) is in LUNA16 `candidates.csv`.
  Steps 04-05 must drop the affected patients from every split rather than let a nodule exist
  with no volume, and the splits' nodule counts will be lower by that amount. `scripts/
  probe_unreadable_nodules.py` prints the overlap, and step 05's leakage check reads the split
  files, so the exclusion has to be written into `make_splits`, not merely remembered.

- **`STEPS.md` step 03 expects ~800 bundle training series; the shipped bundle has 534.** Not
  a bug in this build, a mismatch between the plan and the data. Measured from the bundle's own
  files on 2026-11-10 (`scripts/probe_split_counts.py`, `scripts/probe_split_entry.py`):
  `candidates.csv` names all **888** LUNA16 scans, `annotations.csv` names the **601** series
  that carry a nodule >= 3 mm, and the ten fold JSONs partition exactly those 601. Fold 0's
  `training` list is **534** and its `validation` list is **67** (that is `subset0`). The
  bundle's `train.json` and `inference.json` both point at `dataset_fold0.json` and read
  `training` / `validation` respectively, so 534 is the honest size of "what the pretrained
  detector trained on". `bundle_train_series.txt` records those 534 and the gate asserts the
  invariant that matters (no training series in the held-out fold) rather than a count the
  data does not contain.
- **The 888-series gate line needs `candidates.csv`, not `annotations.csv`.** `STEPS.md` says
  "all 888 series UIDs from the LUNA16 CSVs"; only `candidates.csv` carries 888. Read from
  `annotations.csv` alone the number is 601, which would look like a failure when nothing is
  wrong. The remote gate therefore derives the expected set from `candidates.csv`.
- **`idc-index` 0.13.4 has a different API from the one `JARVIS.md` describes.**
  `IDCClient.get_index()` no longer exists; the index is queried with `sql_query()` and
  `download_dicom_series(seriesInstanceUID=..., downloadDir=..., dirTemplate=...)` takes
  different keyword names than the doc suggests. The downloader is written against the
  installed signature, verified with `scripts/probe_idc_signatures.py`.
- **The IDC v1 and v2 APIs are retired.** `api.imaging.datacommons.cancer.gov/v1` answers
  `410 Gone` and `/v2` answers `410` with "replaced by the IDC v3 API". Only `idc-index`
  (which uses its own index) and `/v3` work. Nothing in this build calls the REST API.
- **`jl exec` does not run a shell.** `jl exec <id> "a && b"` exits 127 because the argument is
  exec'd directly. Use `jl exec <id> bash -c "..."` (and note that `scripts/remote_env.sh`
  needs `bash`, not `sh`, because it sets `pipefail`).

## Gate log

Newest first. For each step: command, real output, PASS/FAIL.

### Step 05 — patient-level splits (frozen)

`src/lungscope/data/splits.py` splits by **patient**, never by series or nodule, because LIDC
ships several series per patient and LUNA16 re-containers the same people under a different UID.

The exclusion that shapes everything: the pretrained detector bundle trained on 534 LUNA16
series, which resolve through the manifest to **533 of the 1,010 patients**. Those 533 may appear
in train or val but never in test. That leaves 477 eligible test patients in two groups:

| Eligible pool | Patients |
| --- | --- |
| LUNA16 fold 0 (in LUNA16, not in the bundle) | 89 |
| LIDC-only (LUNA16 never released these) | 388 |
| **total eligible** | **477** |

152 test patients are drawn from both proportionally, so the test split is ~18% fold-0 by
construction, not 50/50. Asserting 50/50 would fail on correct output.

Frozen sizes (seed 17, `splits/*.csv`, committed):

| Split | Patients | Share | ggo | part_solid | solid | calcified |
| --- | --- | --- | --- | --- | --- | --- |
| train | 706 | 69.9% | 164 | 133 | 1,488 | 218 |
| val | 152 | 15.0% | 40 | 32 | 297 | 36 |
| test | 152 | 15.0% | 19 | 25 | 183 | 25 |

15.2% of patients have no nodule at all (140 of them). They are kept as a stratification bucket
so they do not all fall into train, and they are the detection negatives at training time.

Determinism: two runs with seed 17 produce byte-identical CSVs (checked by hashing). The
allocation is apportionment with largest remainders over nodule-count buckets, not a resample
until the numbers look nice, which is what makes freezing believable.

Guards, all gate-enforced:

- `assert_no_leakage()` — no patient in two splits, and no test patient among the 533.
- `load_split("test")` raises unless `allow_test=True`; a test asserts that **no file under
  `src/`** passes that flag, so only the step 13 evaluation can.
- A test asserts there is no second splitter in `src/`, and that the CSVs are not gitignored.

### Step 05 — PASS (21 local + 7 remote = 28, machine `570495`)

`splits/{train,val,test}.csv` are committed and frozen: 706 / 152 / 152 patients, 69.9 / 15.0 /
15.0. See the plan above for the eligibility arithmetic and the class floors.

Two things this step established that are easy to get wrong later:

- **The bundle exclusion is not cosmetic.** 533 of 1,010 patients resolve to a series the
  pretrained detector trained on. Treating them as ordinary data would leak the pretrained
  weights' own training set into the test split, and the detector's FROC would look better than
  it is.
- **"In proportion" means in proportion to the eligible pool** (89 fold-0 vs 388 LIDC-only), so
  the test split is ~18% fold-0. The first version of the gate asserted a 10-60% band from a
  50/50 intuition and failed on correct output; the test now compares the drawn share to the
  pool share.

### Step 04 — PASS (37 local + 13 remote = 50, machine `570486`)

The nodule table is built, the consensus masks are on disk, and the EDA report is generated by
code from the two parquet files.

```
tests/step04/local ................................. 37 passed
tests/step04/remote/test_step04_remote.py .......... 13 passed
======================== 50 passed in 738.83s (0:12:18) ========================
```

The remote half is slow (12 min) because it re-opens LIDC DICOM series to verify that the
consensus masks line up with the LUNA16 centres; nothing there is a GPU workload.

Findings, all of which cost a rebuild:

- **`pylidc`'s mask helpers do not run under NumPy 2.x.** `Annotation.bbox()`,
  `boolean_mask()`, `contours_matrix()` and `cluster_annotations()` call `np.int`/`np.float`/
  `np.bool`, removed in NumPy 2. The SQLite database itself is intact (6,859 annotations, 41,406
  contours, 1,018 scans), so `lidc.py` queries it directly and rasterises with
  `skimage.draw.polygon` instead of calling those helpers.
- **Contour pairs are `(x, y)` = `(col, row)`, not `(row, col)`.** Parsing them as `(row, col)`
  transposed every mask, and LUNA16 centre agreement came out at a median 68.09 mm instead of
  5.19 mm. `scripts/probe_coord_order.py` measures both orientations; `parse_coords` swaps to
  `(y, x)`. This is the single most expensive mistake of the step.
- **The `contours` table has no slice index**, only `image_z_position` (mm). `SliceGrid` maps mm
  to an index through the scan's own geometry instead of trusting filename order.
- **Matching LUNA16 centres to surfaces fails; match to voxels.** Indexing only the mask
  boundary gave a 3.3% match rate, because a centre inside a 20 mm nodule is >3 mm from its
  surface. Indexing all mask voxels gives 100%: 1,186 points, median diameter delta 1.27 mm
  against a 1.5 mm gate.

Cohort at pass: 2,647 nodules over 878 annotated series (870 patients), 1,387 (52.4%) marked by
at least three readers. Labels: 1,968 solid, 190 part_solid, 223 ggo, 266 missing; 279 calcified,
2,318 not, 50 missing. Median slice thickness 2.00 mm, 11.0% thicker than 2.5 mm.

Two tools were fixed while closing this out:

- `idle_guard.py` now waits out the `Pausing`/`Resuming` states. A resume that landed while the
  previous call was still pausing saw `Running` and refused, and `ensure` gave up with
  `Can only resume a Paused instance`.
- `idle_guard.py` gained `pull <remote> <local>`: `jl download` has the same problem as
  `jl exec`/`jl resume` — it needs a Running instance and leaves it Running. `fetch_eda.py` now
  goes through it.


Remote, on machine `570199` (the resume of `570081`; same data filesystem `fs_id` 4499), through
the step's own gate script — 24 tests, because `run_gate.sh` runs the local half too:

```
$ jl exec 570199 -- bash -c 'cd /home/lungscope && bash scripts/run_gate.sh 03'
== gate: step 03 ==
python : /home/lungscope/.venv/bin/python
prefix : /home/lungscope/.venv
pythonpath: /home/lungscope/src

tests/step03/local/test_step03.py ................ 15 passed
tests/step03/remote/test_step03_remote.py ........ 9 passed
============================= 24 passed in 33.94s ==============================
```

The two local tests added after that run (repository cleanliness) pass on the workstation:

```
$ python -m pytest tests/step03/local -q
.................                                                        [100%]
17 passed in 1.21s
$ python -m pytest tests/step00/local tests/step01/local tests/step02/local tests/step03/local -q
93 passed in 8.78s
```

**Every gate line, and the measured number behind it:**

| `STEPS.md` step 03 line | Result |
| --- | --- |
| all 888 LUNA16 series UIDs found among the LIDC series, every one readable | **888 / 888 present**, 0 unreadable among them |
| ~1,010 patients, ~1,018 CT series, stop if off by more than 5 | **1,010 patients, 1,018 series** — exact |
| every LUNA16 scan has a matched LIDC `patient_id` (100 %) | **89 / 89** matched on `SeriesInstanceUID` |
| `load_scan` succeeds on 20 random scans from each dataset | 20 LIDC + 20 LUNA16, all `(Z, Y, X)` and matching `n_slices` |
| 10 matched pairs: same shape, centre within 1 mm | **10 / 10**, 0 shape mismatches, 0 centre failures |
| bundle downloaded; configs and split files present | 4 configs + `model.pt` (MD5 verified), 33 split JSONs |
| bundle training series saved; ~800; none in `subset0` | **534** saved, **0** overlap with fold 0 validation (see Known issues for the 534 vs 800) |
| `git status` shows nothing from `data/` | asserted against `git ls-files` and `git check-ignore` |

**How the 8 unreadable series were handled.** The first build reported 9 unreadable LIDC series.
`scripts/probe_slice_defects.py` showed one of them was a plane copied twice with identical
pixels; the reader now drops exactly that case and records `dropped 1 exactly duplicated
slice(s)` in the scan's metadata and the manifest's `error` column. The remaining 8 have defects
that cannot be repaired without inventing geometry, so they stay `readable=False` and are listed
under Known issues with the annotations they cost. The first build also took 1,126 s and the
repair build 899 s, which is the honest cost of opening all 1,107 scans.



Remote, on machine `570081`, via the step's own gate script:

```
$ jl exec 570081 bash -c 'cd /home/lungscope && bash scripts/run_gate.sh 01'
== gate: step 01 ==
python : /home/lungscope/.venv/bin/python
prefix : /home/lungscope/.venv
pythonpath: /home/lungscope/src

tests/step01/local/test_step01.py ... 17 passed
============================== 17 passed in 0.09s ==============================
```

Local half (workstation, no instance needed):

```
$ python -m pytest tests/step01/local -q
17 passed in 2.24s
```

Bugs found and fixed while closing this gate:

1. **`tomllib` is 3.11+, the instance is 3.10.** `_pyproject_dependencies()` now falls back to
   `tomli`, then to a regex scan of the `dependencies = [...]` block, so the gate does not
   depend on the interpreter version.
2. **Wrong TOML key.** The same helper read `tomllib.loads(text)["dependencies"]`, but
   `dependencies` lives under `[project]`. Fixed to `["project"]["dependencies"]`.
3. **`jl exec` does not run a shell.** `jl exec <id> "cmd && cmd"` fails with exit 127 because
   the argument is executed directly, not through `sh`. All remote invocations now use
   `bash -c '...'`.
4. **`PYTHONPATH` was missing when calling pytest directly.** `run_gate.sh` sources
   `scripts/remote_env.sh`, which is what exports `PYTHONPATH=/home/lungscope/src`. Bypassing
   the gate script produced a misleading `ModuleNotFoundError: No module named 'lungscope'`.
   Always go through `scripts/run_gate.sh`.

### Step 02 — PASS (14 local; remote folder empty)

```
$ $env:PYTHONPATH="src"; uvx --with scipy --with SimpleITK --with pydicom --with numpy pytest tests/step02/local -q
14 passed in 5.07s
```

| Gate line | Test |
| --- | --- |
| DICOM and `.mhd` equal arrays (max abs diff 0), equal geometry | `test_dicom_and_mhd_agree` |
| `world_to_voxel(voxel_to_world(p))` within 0.01 mm, 100 points | `test_world_voxel_round_trip` |
| Voxel at `world_to_voxel(truth centre)` holds sphere HU ±5 | `test_sphere_centre_has_its_hu[0..2]` |
| `crop_roi` centre in the sphere; ROI centre within 0.5 mm | `test_crop_roi_centre_maps_back_to_truth` |
| Missing middle slice raises `BadGeometry` | `test_missing_middle_slice_raises_bad_geometry` |
| `.png` raises `UnsupportedInput` | `test_png_raises_unsupported_input` |

`tests/step02/remote/` is empty: this step has no GPU work.

- Step 01 (blocked, not passed): `pyproject.toml`, `requirements.txt`, the four remote scripts,
  `src/lungscope/settings.py` and `tests/step01/local` are written. `16 of 17` local tests pass;
  the 17th refuses to pass while `ENVIRONMENT.md` still says `PENDING`, which is deliberate. The
  remote half needs an instance, so no gate output exists for it.
- Step 01 settings bug found and fixed: `.env.example` ships `LUNGSCOPE_DATA_DIR=` with an empty
  value, which pydantic turned into `Path('.')`, so `data_dir` resolved to the current directory.
  `Settings._blank_to_none` now maps blank to `None`.

### Step 00 — 2026-08-13 — PASS

```
$ uvx pytest tests/step00/local -q
37 passed in 3.75s

$ python scripts/precommit_guard.py          # whole staged set, 70 files
GUARD OK

$ git check-ignore -q <each of .env data/raw/x.dcm data/a.mhd runs/x/model.pt \
                       storage/u.zip .venv/x foo.npz>
all ignored: True

$ git check-ignore -q --no-index <each of model_weights/classifier/v1.pt .env.example \
                       src/lungscope/settings.py src/lungscope/data/lidc.py \
                       splits/train.csv scripts/run_gate.sh>
all trackable: True

$ (Get-Item .).Name
lungscope

$ git ls-files | grep -c '^\.env$'
0                                    # .env is not tracked

# canary: tmp_leak.txt containing API_KEY=<32 chars>, staged
$ python scripts/precommit_guard.py
GUARD FAIL [credential] tmp_leak.txt (key=value)
GUARD FAIL: 1 problem(s); nothing was committed.
exit=1
# after `git rm --cached` and deleting it
$ python scripts/precommit_guard.py
GUARD OK
```

`tests/step00/remote/` is empty (no GPU work in this step), so the remote half is vacuously
satisfied, as `JARVIS.md` allows.
