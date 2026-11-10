# ENVIRONMENT.md — where this build runs

Written at steps 01 and 16. Every value here is copied from a command that actually ran on
the instance; nothing is estimated. A value still marked `PENDING` has not been measured yet.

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
