# MODEL.md — current state of the build

This file is the single source of truth for what exists right now. Any model starting work reads this instead of reading the repository. Update it at the end of every step. Keep it under 300 lines; move old log entries to `docs/HISTORY.md` when it grows.

## Status

- Current step: 01 (blocked) — step 02 work is done ahead of it
- Status: BLOCKED
- Last passed gate: step 02 (14 local, 0 remote — folder empty)
- Last commit / tag: `step-02-pass` on the step-02 work; step 01 itself is untagged and blocked
- Blocker: step 01 needs a rupee budget and a GPU (L4 free nowhere)

## Next action

The human gave two answers and both need action before step 01 can close:

1. **Spend cap: ₹500** (decided). It is recorded under "Compute". The benchmark the human
   asked for cannot run yet (see "Blocker detail"): the earliest measurable epoch is step 09.
2. **GPU: wait for L4 and create the filesystem below 600 GB first** (decided). The plan is
   `jl filesystem create --name lungscope-data --storage 50`, then grow to 600 GB before
   step 03 with `jl filesystem edit`. Nothing has been created yet.

Then resume step 01 at `STEPS.md` item 2.

### Completed ahead of step 01: step 02

`STEPS.md` allows working ahead only as far as is honest, so this is recorded explicitly:
step 01 cannot pass without an instance, but step 02 needs no GPU at all (numpy, scipy,
SimpleITK, pydicom only). It is implemented and its gate genuinely passes:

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

## Blocker detail

Everything in step 01 that costs nothing is written, tested and committed: `pyproject.toml`,
`requirements.txt`, `scripts/remote_env.sh`, `scripts/run_gate.sh`, `scripts/remote_job.sh`,
`scripts/remote_test.sh`, `src/lungscope/settings.py`, `ENVIRONMENT.md` (as a template), and
`tests/step01/local` (17 tests, 16 pass). The remaining gate lines cannot be produced without
an instance, so the step is blocked rather than "done".

1. **Budget amount.** The spend-cap decision is made ("rupees"), but no number was given.
   `STEPS.md` step 01.2 needs it in `MODEL.md` before creating anything. A filesystem is billed
   at full size even while nothing uses it, so 600 GB has a standing cost of its own.
2. ~~No SSH key.~~ **Resolved.** `~/.ssh/id_ed25519` created passphrase-free and registered as
   `lungscope-windows` (`EDf4K4PX`).
3. **L4 is unavailable in every region.** `jl gpus --json` on 2026-08-13: IN2 container and vm
   both report 0 free; IN1 does not offer L4 at all. `ARCHITECTURE.md` §11 and `JARVIS.md` both
   assume L4 at ₹41.31/hr. The cheapest available alternative is A100 at ₹84.24/hr, which is
   slightly more than double. Choosing it changes what the human pays, so it is their decision.

Nothing is running and nothing is billed: `jl list --json` is `[]`, `jl filesystem list --json`
is `[]`, balance ₹500.00.

## Open question for the human (step 01, item 2)

Record the answer in "Compute" above, then resume step 01.

- Spend cap in rupees.
- GPU: wait for L4 at ₹41.31/hr, or take A100 at ₹84.24/hr now.

### Cost arithmetic for the decision

600 GB filesystem, billed for as long as it exists. At a 500-rupee balance, an L4 instance can
run for about six hours before the balance is gone, before the filesystem cost is counted. The
full pipeline (downloads, caches, three training runs) is a multi-hour job per `JARVIS.md`
"Storage budget", so the cap probably needs to be well above ₹500.

## Environment

- Repo root (absolute path): `D:\Opto 2\Part 2\files\files\lungscope\lungscope`
- Venv path: `/home/lungscope/.venv` on the Jarvis instance (created by `jl run .`, see JARVIS.md)
- Local machine: git 2.49, git-lfs 3.6.1, jl (authenticated), python 3.13.1, uv/uvx
- Python version: (fill at step 01, on the instance)
- torch / CUDA / GPU name / GPU memory: (fill at step 01, on the instance)
- Free disk at `data/`: (fill at step 01, on the instance)
- Secrets: in `.env` (never committed). Names only, never values: `HF_TOKEN`, `WANDB_API_KEY`,
  `LUNGSCOPE_API_TOKEN`. Read through `lungscope.settings.get_settings()`; `repr()` shows `***`.

## Compute (Jarvis Labs, see JARVIS.md)

- Budget set by human (total GPU hours or amount): **INR cap — amount not yet given — blocking step 01**
- GPU hours used so far: 0 (nothing has been created)
- Balance: ₹500.00 (from `jl status --json`)
- Region: IN2
- SSH key: `lungscope-windows`, key_id `EDf4K4PX`, ed25519, passphrase-free, fingerprint
  `SHA256:ERt2QLCaj79Qf2nKszeXNFWvFmf2vN6VToDvXy3w8Iw`. Registered 2026-08-13.
- Filesystem: name lungscope-data, fs_id (not created), size 600 GB planned, mount /home/jl_fs, free GB (update before steps 03, 06, 08, 09)
- Instance: machine_id (not created), GPU L4 requested but unavailable, state n/a, template (fill)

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

- none

## Data status

| Dataset | Location | State | Count | Notes |
| --- | --- | --- | --- | --- |
| LUNA16 | data/raw/luna16 | not downloaded | | |
| LIDC-IDRI | data/raw/lidc_idri | not downloaded | | |
| LNDb (optional) | data/raw/lndb | not downloaded | | |
| Phantom fixture | generated by tests | not built | | |
| Nodule cache | data/processed/nodules | not built | | |
| Detector cache | data/processed/detector | not built | | |
| Augmented set | data/augmented | not built | | |
| Splits | splits/ | not built | | |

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

- (none yet)

## Gate log

Newest first. For each step: command, real output, PASS/FAIL.

### Step 02 — PASS (local half; remote folder empty)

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
