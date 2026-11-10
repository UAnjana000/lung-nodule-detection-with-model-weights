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

| Item | Value |
| --- | --- |
| Region | IN2 |
| GPU | L4, 24 GB (target; see `MODEL.md` Known issues for availability) |
| machine_id | PENDING |
| Template | PENDING |
| State | PENDING |
| Python (remote) | PENDING |
| torch / CUDA | PENDING |
| Filesystem | `lungscope-data`, 600 GB, mounted at the Jarvis filesystem mount point |
| fs_id | PENDING |
| Free space on the filesystem | PENDING |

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
