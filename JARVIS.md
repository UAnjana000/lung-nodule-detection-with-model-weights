# JARVIS.md — where things run (historical + backup reference)

> **Retired (2026-11-20):** Do not contact JarvisLabs. Live compute is Google Colab and persistent storage is Google Drive. This file remains because the step 01 gate checks that it states the instance is **always paused** and names `scripts/idle_guard.py`. That script refuses to execute `jl`.

The coding agent (Claude Code) runs on your own machine. Jarvis Labs is used only for compute and data. Use the `jarvislabs` skill for exact command syntax; this file fixes the layout and the rules.

## Layout

| What | Where | Why |
| --- | --- | --- |
| Git repo, `MODEL.md`, commits, `jl` token | your machine | secrets and history never leave it |
| Datasets, caches, augmented set, training runs, staged weights | Jarvis filesystem `lungscope-data`, mounted at `/home/jl_fs` | survives pause and destroy; shared by any instance in the region |
| Code copy + the dedicated venv | GPU container, `/home/lungscope/` and `/home/lungscope/.venv` | created by `jl run . ...`; kept across pause. The remote folder takes the name of your local folder, so the local repo folder must be named `lungscope` |
| Published weights | `model_weights/` in git (pulled back from the instance) | the backend loads only these |

Remote paths, fixed for every step:

```
LUNGSCOPE_DATA_DIR=/home/jl_fs/data
LUNGSCOPE_RUNS_DIR=/home/jl_fs/runs
LUNGSCOPE_WEIGHTS_STAGING=/home/jl_fs/model_weights_staging
LUNGSCOPE_STORAGE_DIR=/home/jl_fs/storage
PYTHONPATH=/home/lungscope/src
```

`scripts/remote_env.sh` exports exactly these and is sourced by every remote script. `PYTHONPATH` is needed because `jl run` installs the dependencies from `pyproject.toml` but not the package itself. No file in `src/` or `backend/` may contain the string `/home/jl_fs`; paths come from `lungscope.settings` only.

Nothing generated is ever written inside `/home/lungscope/`. `jl run .` syncs that folder with `rsync --delete`, so any file there that is not on your machine is removed on the next run (only `.venv/`, `.git/` and `__pycache__/` are spared). The remote copy has no `.git`.

On a container only `/home` survives a pause. `apt` installs and files in `/root` or `/tmp` are gone after resume, so remote scripts must recreate what they need (for example `~/.pylidcrc`) every time.

## One-time setup (step 01)

1. On your machine: `bash scripts/jarvis_bootstrap.sh`. It installs `jl`, runs `jl setup` (which asks for your token and installs the Claude Code skill), and registers an SSH key.
2. `jl gpus --json` — confirm L4 is available in IN2.
3. `jl filesystem create --name lungscope-data --storage 600 --region IN2 --yes --json`. Record `fs_id` in `MODEL.md`. Size reasoning is in "Storage budget" below.
4. `jl create --gpu L4 --storage 100 --fs-id <fs_id> --region IN2 --name lungscope-l4 --yes --json`. Record `machine_id`.
5. `jl exec <id> -- sh -lc 'df -h /home/jl_fs && nvidia-smi && python -c "import torch;print(torch.__version__, torch.version.cuda)"'`. Record the output.

Ask the human before step 3 and step 4: both start billing. The filesystem is billed at full size for as long as it exists.

## The dedicated venv

`jl run . --script <file> --on <id>` syncs the repo to `/home/lungscope/` and creates `/home/lungscope/.venv`, which can see the template's PyTorch and CUDA. That venv is the project's environment. So:

- `pyproject.toml` (and `requirements.txt`) list everything except `torch` (the template provides it; listing it makes uv download it again).
- `requirements.lock` is produced on the instance: `jl exec <id> -- sh -lc 'cd /home/lungscope && .venv/bin/pip freeze' > requirements.lock`.
- `ENVIRONMENT.md` records the remote venv path, Python, torch, CUDA, GPU and template.
- Your machine needs no ML packages. `scripts/precommit_guard.py` uses only the standard library.

## Running a gate or a job

Every step's tests are split into two folders:

- `tests/stepNN/local/` — need git or only the repo files. Run on your machine: `uvx pytest tests/stepNN/local -q` (uv is installed by the bootstrap script; these tests use the standard library only).
- `tests/stepNN/remote/` — need the venv, data or the GPU. Run on the instance through `scripts/remote_test.sh NN`, which resumes the instance if parked, does `jl run . --script scripts/run_gate.sh --on <id> --yes --json -- NN`, waits, prints the tail, and **pauses the instance again**. `scripts/run_gate.sh` sources `scripts/remote_env.sh` and runs `pytest tests/stepNN/remote -q`.

A gate passes when both folders pass. A folder may be empty for a step.

Long jobs (downloads, caches, augmentation, training): `python scripts/idle_guard.py job <module> <args>`, which is `jl run . --script scripts/remote_job.sh --on <id> --yes --json -- <python module> <args>` wrapped in resume-then-pause. Never `--follow`. `scripts/remote_job.sh` sources `scripts/remote_env.sh` and runs `python -m <module> <args>`. Write the `run_id` under Active jobs in `MODEL.md` and commit before waiting. Run records live in `~/.jl/runs/` on your machine, so monitor from the same machine that started the run. The instance stays up for the duration of the run and is paused when it ends.

Training scripts save a checkpoint to `/home/jl_fs/runs/<name>/` at least every 30 minutes and accept `--resume`. If the instance is paused or a session dies, resume the instance and restart the same command with `--resume`.

To look at the dashboard (step 15): start the backend on the instance as a detached job, then on your machine open a tunnel with the SSH command from `jl ssh <id> --print-command`, adding `-N -L 8000:127.0.0.1:8000`. The page is then at `http://localhost:8000/`.

## Getting weights back

The order is always the same (steps 09, 10, 11):

1. Remote: training finishes and its validation floor is met. `python -m lungscope.weights.stage <model> <run_dir>` copies the best checkpoint to `LUNGSCOPE_WEIGHTS_STAGING/<model>/<version>.pt` and writes `<version>.json` next to it (architecture arguments, preprocessing, metrics, thresholds, training data description, sha256).
2. Local: `jl download <id> /home/jl_fs/model_weights_staging/<model> ./model_weights/<model> -r`
3. Local: `python3 scripts/publish_weights.py --register <model> <version>` — standard library only. It checks the sha256, adds the entry to `model_weights/MANIFEST.json` with the current git commit, and sets it active.
4. Remote: run the step's remote gate. `jl run .` uploads `model_weights/` to the instance, and the tests load the model through `load_weights` only.
5. Local: commit (Git LFS takes the `.pt` files) and tag.

## Storage budget

Filesystem size: 600 GB. Planned use (approximate; replace with real numbers in `MODEL.md` as each item is written):

| Item | Written in step | Where under `/home/jl_fs` | Approx. size |
| --- | --- | --- | --- |
| LIDC-IDRI CT series | 03 | data/raw/lidc_idri | ~125 GB |
| LUNA16 CSVs + one subset of images | 03 | data/raw/luna16 | ~13 GB |
| LIDC XML + MONAI bundle | 03 | data/raw, data/bundles | ~2 GB |
| Nodule crop cache (128³, compressed `.npz`) | 06 | data/processed/nodules | ~10–16 GB |
| Detector cache (full scans resampled to the bundle spacing, `.nii.gz`) | 06 | data/processed/detector | ~60–130 GB |
| Offline augmented set (compressed `.zraw`) | 08 | data/augmented | ~50–70 GB |
| Training runs and checkpoints | 09–11 | runs | ~10–20 GB |
| Weights staging | 09–11 | model_weights_staging | < 2 GB |
| **Total planned** | | | **~270–380 GB** |
| Headroom (later tuning runs, LNDb, re-runs) | | | ~220 GB |

Disk rule: before any step that writes more than 20 GB (03, 06, 08, 09), run `jl exec <id> -- df -h /home/jl_fs`, write the free space in `MODEL.md`, and compare it with this table. If less than 50 GB would remain after the write, stop and ask the human to grow the filesystem (`jl filesystem edit <fs_id> --storage <GB> --yes --json`; it can only grow and may return a new `fs_id`).

## Data downloads (step 03)

- LIDC-IDRI CT series: from Imaging Data Commons with `idc-index` (public cloud buckets, no login; filter collection `lidc_idri`, modality CT). Run it on the instance into `/home/jl_fs/data/raw/lidc_idri`, with a folder layout that starts with the patient ID (`LIDC-IDRI-0001/<study>/<series>/`), which is the layout pylidc expects.
- LIDC XML annotations: the XML-only archive linked from the TCIA LIDC-IDRI page. pylidc also ships the annotations in its own database.
- LUNA16: download the CSV files (annotations, candidates, subset/series lists) in full. The LUNA16 images are the same LIDC series in `.mhd` format, so download the `.mhd` images of `subset0` only, for the format test and the step 03 pair check. Also download the MONAI LUNA16 data-split files named in the bundle's README; they list which series the pretrained detector trained on (folds 1–9) and validated on (fold 0 = `subset0`). This saves roughly 120 GB and the GPU hours to fetch it. If the MONAI bundle's fine-tuning needs LUNA16-format input, convert from the LIDC DICOM instead.
- MONAI bundle: into `/home/jl_fs/data/bundles/`.

If any source needs a login or a licence click, stop and ask the human.

## The instance is paused by default

**The instance is paused by default.** Not "paused before you stop" — it is always paused except
while a job is running on it: woken for the work, parked again when the work ends. On 2026-11-10
the instance ran 3 h 01 m for one CPU manifest build with the GPU at 0 %, which cost about Rs 133
for no compute; `scripts/idle_guard.py` exists so that cannot happen again.

Every command that needs the instance goes through the guard:

| What you want | Command |
| --- | --- |
| a step gate | `python scripts/idle_guard.py gate NN` (or `scripts/remote_test.sh NN`) |
| a long job | `python scripts/idle_guard.py job <module> <args>` |
| a quick look (log, count, one script) | `python scripts/idle_guard.py exec "<shell command>"` |
| anything else | `python scripts/idle_guard.py guard -- <command...>` |
| park it now | `python scripts/idle_guard.py pause` |
| park it if idle | `python scripts/idle_guard.py watch --once` |
| what is it doing | `python scripts/idle_guard.py probe` |

Each of the first four resumes if parked, runs, then pauses in a `finally`, so a failed gate or
a crashed training run cannot leave the GPU billing.

**A bare `jl exec` is the one path that leaks, so it is not allowed.** On 2026-11-10 the instance
was woken with raw `jl exec` for inspection commands all session; it never went back to Paused,
and every wake-up returned a *new* `machine_id` (`570081` → `570199` → `570201` → `570202` →
`570206`) that billed a minimum of about Rs 0.73 for a command that took a second. `idle_guard.py
exec` exists so the quick command has a safe form; if a command must run for hours, it is a `job`,
not an `exec`.

Rules that go with it:

- `jl resume` may return a **new `machine_id`**. The guard re-reads the live id before pausing,
  and prints the resumed id on stderr. Update `MODEL.md` from that output, never from memory.
- A job that must outlive the session is a real training run: start it with `job`, write its
  `run_id` in `MODEL.md`, and keep the checkpoint interval at 30 minutes or less so a pause is
  cheap. Do not park an instance that has a training job in flight.
- The **data filesystem cannot attach to a CPU VM** and works only in its own region (IN2), so
  there is no cheap instance that can read `/home/jl_fs`. Parking, not downsizing, is the lever.
- The 600 GB filesystem bills at full size for as long as it exists, even paused. Removing it is
  the only way to stop that line, and its size can only grow — so ask before creating one.
- Never `jl destroy` or `jl filesystem remove` without the human saying so.
- `MODEL.md` has a budget line set by the human. Before each long job, write the estimated GPU
  hours. If the total would pass the budget, ask first.
- Spot instances are cheaper and can be paused by Jarvis at any time. Use them only for training
  with `--resume`, and only if the human agrees.

### Which steps actually need the GPU

Steps 00–05 are CPU work (git, DICOM parsing, pandas, pylidc). Steps 06–11 need the GPU. Steps
12–16 are mostly inference and web work. On a CPU-only step the guard still resumes and pauses,
but it will also `NOT pausing` if a tracked worker is still alive — that is deliberate, because
killing a running cache build is worse than one more billing hour.


