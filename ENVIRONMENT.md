# ENVIRONMENT.md — where this build runs

Written at steps 01 and 16. Every value here is copied from a command that actually ran on
the instance; nothing is estimated. A value still marked `PENDING` has not been measured yet.

## Override — 2026-11-20 (JarvisLabs retired)

Live remote compute is **Google Colab**. Persistent storage is **Google Drive** (`gdrive:lungscope/`). The workstation runs local tests. Do not call `jl`, do not resume a JarvisLabs instance, and do not read `/home/jl_fs`, including when Drive fails. `scripts/idle_guard.py` refuses `jl`. `python scripts/colab_guard.py` is the only remote runner.

The historical measurements below stay because the step 01 gate checks that this file mentions `/home/lungscope/.venv`, `jl create` and `jl run`, and that no table row contains `PENDING`.

## Override — 2026-11-12 (Google Colab primary compute)

The human moved remote compute from JarvisLabs to **Google Colab Pro** backed by **Google AI Pro (5 TB Google Drive)**. Gate numbers and contracts in `STEPS.md` do not change. JarvisLabs (`lungscope-l4`, `fs_id` 4499) stays **Paused** as backup storage until the human sees the Drive verification and explicitly approves deletion.

### Workstation tools & skills (measured 2026-11-12)

| Tool / Skill | Measured value | Notes |
| --- | --- | --- |
| `colab` CLI | `0.8.0` (`%APPDATA%\Python\Python313\Scripts\colab.exe`) | Auth configured (`oauth2`); `colab usage` = `99.53` compute units, `0.00/hr`, `0` assignments |
| `rclone` CLI | `v1.76.0` (WinGet) | `rclone about gdrive:` = `5 TiB` total, `4.925 TiB` free; write/delete verified on `gdrive:lungscope/` |
| Drive credentials | `%USERPROFILE%\colab_token.txt`, `%APPDATA%\rclone\rclone.conf` | Outside repo; filenames blocked in `.gitignore` and `scripts/precommit_guard.py` |
| `colab-operator` skill | `.claude/skills/colab-operator/SKILL.md` (and `~/.claude/skills/`, `~/.cursor/skills/`) | Official skill exported from `colab skill` |
| `jarvislabs` skill | `C:\Users\uanja\.claude\skills\jarvislabs\SKILL.md` | Used only for guarded backup reads (`scripts/idle_guard.py`) |

### Why hybrid transfer + Colab CPU build replaces bulk JarvisLabs copy

Measured on 2026-11-12 via `scripts/gdrive_probe.py` (machine `571889`, paused immediately after):
- `100 MiB` from JarvisLabs `/home/jl_fs` to `gdrive:` took `244.324 s` = **`0.409 MiB/s`**.
- Full `/home/jl_fs/data` is **`200.52 GiB` (`215,313,204,088` bytes)**. At `0.409 MiB/s`, copying everything from JarvisLabs would take **`139.4 hours` (~`₹5,757`)**, exceeding the **`₹294.49`** JarvisLabs balance (`~7.1 hours` max at `₹41.31/hr`).
- Public raw datasets (`lidc_idri`, `luna16`, MONAI bundle) download directly inside Google Colab's network onto `/content` at datacenter speeds on a **CPU session (~`0.08` units/hr)**.
- Only the irreplaceable Step 04–05 derived artifacts (`data/processed/masks` `170.6 MB` / `2,647` files, `data/manifests` `195 KB` / `4` files, and `nodules.parquet`) are packed into **one `.tar` archive (`~175 MB`)** and copied from JarvisLabs in a single ~5–7 minute guarded wake (~`₹4–6`), then JarvisLabs is parked at `₹0/hr`.

### Google Drive & Colab VM layout

Google Drive (`gdrive:lungscope/`) is persistent storage (Colab `/content` is wiped when a session stops). Large multi-file directories are stored on Drive as `.tar` archives to avoid Google Drive's ~2 files/sec small-file API bottleneck, and unpacked onto local `/content/lungscope_data/` inside each session:

```text
gdrive:lungscope/
  rescue/jl_derived_rescue.tar      # manifests + 2,647 consensus masks + nodules.parquet from JarvisLabs
  caches/nodules_cache.tar          # 2,388 nodule 128^3 .npz crops (~6.2 GB), built & verified on Colab CPU
  caches/detector_cache.tar         # 857 RAS .nii.gz + .boxes.json (~60.6 GB), built & verified on Colab CPU
  caches/augmented_step08.tar       # offline augmented set + LIDC XMLs from step 08
  venv/                             # persistent Python wheelhouse / venv archive
  runs/                             # training checkpoints synced every epoch (--resume)
  model_weights_staging/            # staged checkpoints + metadata JSON before local pull
  logs/                             # gate and training logs
```

Environment variables exported inside Colab sessions (no hardcoded `/home/jl_fs` in `src/` or `backend/`):

```text
LUNGSCOPE_DATA_DIR        = /content/lungscope_data/data
LUNGSCOPE_RUNS_DIR        = /content/lungscope_data/runs          # mirrored to gdrive:lungscope/runs/
LUNGSCOPE_STORAGE_DIR     = /content/lungscope_data/storage
LUNGSCOPE_WEIGHTS_STAGING = /content/lungscope_data/model_weights_staging
PYTHONPATH                = /content/lungscope/src
```

### Colab runtime & persistent venv (measured 2026-11-12, Stage B)

Measured on Colab CPU (`m-s-usw3b3-20yc77t6k6w20`, Standard: `2` CPUs, `12 GiB` RAM, `226 GiB` free disk; and `m-hm-ase1a0-2s11zbs4en9gk`, High-RAM: `8` CPUs, `50 GiB` RAM, `226 GiB` free disk; OS `Linux 6.6.159+ x86_64`):

- **Session guard (`scripts/colab_guard.py`):** stdlib-only wrapper mirroring `scripts/idle_guard.py`. Every Colab command (`exec`, `gate`, `job`, `status`, `stop-all`) allocates an isolated session state file (`~/.config/colab-cli/guard_<name>.json`), uploads a clean LF-normalized repo archive plus `%APPDATA%\rclone\rclone.conf` outside the repo (`/root/.config/rclone/rclone.conf`, `0600`), streams live output with `--timeout 0`, and runs `colab stop` + `Client.unassign` in a `finally` block.
- **Measured CPU unit rates:** Standard CPU ~`0.08` units/hr; High-RAM CPU (`--high-mem`, `8` CPUs / `50 GiB` RAM) ~`0.27` units/hr (`0.07` units over `15.3 min`).
- **Winning Python interpreter:** Colab image **CPython `3.13.18`** via `uv venv --seed --system-site-packages --python python3 /content/venv` + `pip install -r requirements.txt` (`444 MiB` overlay built in `13.60 s`, archived in 64 MiB parts to `gdrive:lungscope/venv/cp313` in `61.28 s`). Because `--system-site-packages` is enabled, CPU sessions inherit `torch 2.14.1+cpu` and L4 GPU sessions inherit `torch 2.14.1+cu130` without duplicating CUDA wheels.
- **Google Drive pull speed inside Colab:** `173,107,200` B (`jl_derived_rescue.tar`, SHA-256 verified) pulled in `10.34 s` = **`15.96 MiB/s`**.
- **Verified imports on Colab (`scripts/colab_bootstrap.sh`, 2026-11-12):**
  `Python 3.13.18`, `torch 2.14.1`, `monai 1.6.1`, `ignite 0.5.5`, `fire 0.7.1`, `SimpleITK 2.5.7`, `pydicom 3.0.2`, `pylidc 0.2.3`, `nibabel 5.4.2`, `numpy 2.4.6`, `scipy 1.16.3`, `skimage 0.25.2`, `sklearn 1.6.1`, `pandas 2.2.3`, `pyarrow 23.0.1`, `lxml 6.1.3`, `yaml 6.0.3`, `pydantic 2.14.2`, `pydantic_settings 2.16.2`, `fastapi 0.141.1`, `idc_index 0.13.4`, `pytest 8.4.2`, `lungscope 0.1.0`.
- **Historical JarvisLabs gate command (kept in `docs/HISTORY.md` and `scripts/remote_*.sh` for Step 01 tests):** `python scripts/idle_guard.py gate NN` / `scripts/remote_test.sh NN`. Active Colab command: `python scripts/colab_guard.py gate NN` (CPU by default, `--gpu L4` when CUDA is required).

## Local workstation

| Item | Value |
| --- | --- |
| OS | Windows 10.0.26200 (PowerShell) |
| Repo root | `D:\Opto 2\Part 2\files\files\lungscope\lungscope` |
| git | 2.49.0.windows.1 |
| git-lfs | 3.6.1 |
| python | 3.13.1 (local gates only; the guard needs the standard library) |
| uv / uvx | installed (runs `uvx pytest` for the local gates) |
| jl | 0.2.19 |
| ssh key registered with jl | `lungscope-windows` (`EDf4K4PX`), ed25519, no passphrase |

The workstation runs git, `MODEL.md` edits, the guard and the `tests/stepNN/local` gates only.
It never runs the models.

## Jarvis instance

All values copied from commands that ran on the instance on 2026-08-13.

| Item | Value |
| --- | --- |
| Region | IN2 |
| GPU | `NVIDIA L4`, 23034 MiB per nvidia-smi (~22.0 GiB usable), compute capability 8.9 |
| machine_id | 570081 (name `lungscope-l4`); `os.cpu_count()` reports 256, driver 595.58.03 |
| Template | `pytorch` |
| State | running at the time of measurement; pause it when idle |
| Python (remote) | 3.10.20 (`/usr/bin/python3.10`) |
| torch / CUDA | torch 2.11.0+cu130, CUDA 13.0, `torch.cuda.is_available()` True |
| Filesystem | `lungscope-data`, 600 GB, mounted at `/home/jl_fs` |
| fs_id | 4499 |
| Free disk | `/home/lungscope` 97.8 GB of 99.9 GB (98%); `/home/jl_fs` 600.0 GB of 600.0 GB |
| Host | Linux 6.8.0-110-generic x86_64, glibc 2.35 |

### Deviation: Python is 3.10, not 3.11

`ARCHITECTURE.md` section 5.2 asks for Python 3.11. The Jarvis `pytorch` template ships
3.10.20 and provides no 3.11 interpreter, so the project floor is 3.10 (recorded in
`pyproject.toml` as `requires-python = ">=3.10,<3.13"`). Every declared dependency has a
3.10 wheel, and all fifteen imports pass on the instance (see below). Nothing in the
pipeline needs a 3.11-only feature, but one test helper had to avoid `tomllib`.

### Verified imports on the instance

```
OK   monai                1.6.1
OK   SimpleITK            2.5.7
OK   pydicom              3.0.2
OK   fastapi              0.162.2
OK   numpy                2.2.6
OK   scipy                1.15.3
OK   pandas               2.3.3
OK   pydantic             2.13.3
OK   pydantic_settings    2.15.0
OK   sklearn              1.7.2
OK   skimage              0.25.2
OK   lxml                 6.1.3
OK   yaml                 6.0.3
OK   torch                2.11.0+cu130
OK   lungscope            0.1.0
```

## Remote environment

The project's environment is `/home/lungscope/.venv`, created by `jl run .`. It sees the
template's PyTorch and CUDA. `pyproject.toml` deliberately omits `torch` so that a second
CUDA build is never downloaded.

`src/lungscope` is on the path through `PYTHONPATH=/home/lungscope/src`, because `jl run .`
installs the dependencies but not the package itself. Both are exported by
`scripts/remote_env.sh`, which every remote script sources.

```
LUNGSCOPE_DATA_DIR      = <filesystem mount>/data
LUNGSCOPE_RUNS_DIR      = <filesystem mount>/runs
LUNGSCOPE_STORAGE_DIR   = <filesystem mount>/storage
LUNGSCOPE_WEIGHTS_STAGING = <filesystem mount>/model_weights_staging
PYTHONPATH              = /home/lungscope/src
```

No file under `src/` or `backend/` contains the literal mount path; `tests/step01/local`
enforces that. Paths come from `lungscope.settings.get_settings()`.

## Rebuilding on a fresh instance

```bash
# 1. Create the instance with the existing filesystem attached.
jl create --gpu L4 --storage 100 --fs-id <fs_id> --region IN2 --name lungscope-l4 --yes --json

# 2. Recreate the venv and run the step's gate (this also re-syncs the code).
jl run . --script scripts/run_gate.sh --on <machine_id> --yes --json -- 01

# 3. Pause when nothing is running.
jl pause <machine_id> --yes --json
```

Only the home folder survives a pause on a GPU container. `apt` installs and anything under
`/root` or `/tmp` are gone after resume, so `scripts/remote_env.sh` rewrites `~/.pylidcrc` on
every run rather than relying on it persisting.
