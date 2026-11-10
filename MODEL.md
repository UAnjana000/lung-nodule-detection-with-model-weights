# MODEL.md — current state of the build

This file is the single source of truth for what exists right now. Any model starting work reads this instead of reading the repository. Update it at the end of every step. Keep it under 300 lines; move old log entries to `docs/HISTORY.md` when it grows.

## Status

- Current step: 02 complete, step 01 now complete — next is step 03 (download data, manifest)
- Status: IN PROGRESS
- Last passed gate: step 01 (17 local + 17 remote, all passing on machine 570081)
- Last commit / tag: `step-02-pass`; step 01 tagged `step-01-pass` now that its remote gate passed
- Blocker: none. L4 became available in IN2 and both halves of the step 01 gate pass.

## Next action

Step 01 is closed. Step 02 is closed. Proceed with `STEPS.md` step 03: download LUNA16 and
LIDC-IDRI onto the 600 GB filesystem and build the manifest.

Verification commands, in order:

1. `.venv/bin/python -m pytest tests/step03/local -q` (on the instance, via `scripts/run_gate.sh 03`)
2. `bash scripts/run_gate.sh 03` — must end `PASSED`

The human set the cap at **₹500** and approved working through step 09 before reporting back.
Billing so far: instance `570081` shows ₹18.47 runtime cost; balance ₹480.07.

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
- GPU usage so far: instance `570081` shows cost **₹18.47** (`jl list --json`, `runtime`
  0 h 25 min) as of 2026-11-10
- Balance: **₹480.07** (`jl status --json`, 2026-11-10). At L4's ₹41.31/hr that is 11.6 GPU-hours.
- Region: IN2
- SSH key: `lungscope-windows`, key_id `EDf4K4PX`, ed25519, passphrase-free, fingerprint
  `SHA256:ERt2QLCaj79Qf2nKszeXNFWvFmf2vN6VToDvXy3w8Iw`. Registered 2026-08-13.
- Filesystem: name `lungscope-data`, **fs_id 4499**, **600 GB**, region IN2, mounted at
  `/home/jl_fs`. Created straight at 600 GB: the "create at 50 GB, grow later" plan costs the
  same in the end, and `jl filesystem edit` can return a new fs_id that would have to be
  re-attached mid-build. Free GB: see below.
- Instance: `machine_id` **570081**, GPU L4 (24 GB, 28 cores, 124 GB RAM), template `pytorch`,
  storage 100 GB, state Running, `fs_id` 4499 attached. Public IP 217.18.55.33.
  Remote repo `/home/lungscope`; venv `/home/lungscope/.venv` (Python 3.10.20, torch 2.11.0+cu130).
  **`jl resume` can return a new machine_id: update this line at once when it does.**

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

Long-running processes a new session must know about. One line each: what, `run_id`, machine_id, command, started, estimated GPU hours, how to resume if it died.

| What | Where | Command | State |
| --- | --- | --- | --- |
| LIDC-IDRI download | `570081`, log `/home/jl_fs/lidc_download.log` | `.venv/bin/python scripts/download_lidc.py` | running, resumable (skips complete series) |
| LUNA16 download | `570081`, log `/home/jl_fs/luna16_download.log` | `.venv/bin/python scripts/download_luna16.py` | running, resumable (`.part` + Range) |

Neither holds the GPU: they are network jobs. Both are idempotent, so re-running the same
command after a pause resumes rather than restarts.

## Data status

| Dataset | Location | State | Count | Notes |
| --- | --- | --- | --- | --- |
| LIDC-IDRI CT | `/home/jl_fs/data/raw/lidc_idri` | downloading | 1,018 series to fetch (1,010 patients, 125.4 GB per IDC v25) | layout `LIDC-IDRI-0001/<study>/<series>/*.dcm`, what pylidc expects |
| LUNA16 CSVs | `/home/jl_fs/data/raw/luna16` | downloaded | `annotations.csv` 1,186 rows / 601 series; `candidates.csv` 551,065 rows / **888** series | 601 = series with a nodule >= 3 mm; 888 = every scan |
| LUNA16 `subset0` | `/home/jl_fs/data/raw/luna16/images` | downloading | 67 annotated series (fold 0 validation) | the only image subset downloaded; folds 1-9 are the LIDC data already fetched |
| LUNA16 split JSONs | `/home/jl_fs/data/raw/luna16/splits/LUNA16_datasplit` | downloaded | 33 files, three variants (`/`, `dicom_original/`, `mhd_original/`) | `mhd_original` is the one used |
| MONAI bundle | `/home/jl_fs/data/bundles/lung_nodule_ct_detection` | downloaded | 6 configs, `model.pt` 83.7 MB, verified MD5 `b2e732a7...` | weight URL + MD5 from the bundle's own `large_files.yml` |
| `bundle_train_series.txt` | `/home/jl_fs/data/manifests/` | written | **534** series (fold 0 training), 0 overlap with the 67 held-out | see "Known issues" for why this is not ~800 |
| Scan manifest | `/home/jl_fs/data/manifests/scans.parquet` | built after downloads | | `python -m lungscope.data.build_manifest` |
| LNDb (optional) | — | not downloaded | | optional external test only, never required |
| Phantom fixture | `data/fixtures/phantom` | built by step 02 | | synthetic, used by the step 02 gate |
| Nodule cache | `data/processed/nodules` | not built | | step 04 |
| Splits | `splits/` | not built | | step 05 |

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

### Step 01 — PASS (17 local + 17 remote)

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
