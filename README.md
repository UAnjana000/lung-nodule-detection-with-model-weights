# LungScope

LungScope is a 3D lung-nodule detection, segmentation and characterisation system for chest CT: a
MONAI detector finds candidate nodules, a segmenter draws the nodule outline, a classifier decides
solidity (ground-glass, part-solid, solid) and calcification, and a Grad-CAM review dashboard shows
where the classifier looked. It reads a DICOM series or a `.mhd` + `.raw` pair and reports position,
diameter, volume and label per nodule.

**NOT FOR CLINICAL USE.** LungScope is a research prototype. The Fleischner tab lists
image-derived parameters, and the report records the reviewer’s assessment.

Start at [START.md](START.md). That file sends you to `MODEL.md` (current state) and then to one
step in `STEPS.md`. `ARCHITECTURE.md` describes the design and `JARVIS.md` where compute and data
previously lived. `ENVIRONMENT.md` records the workstation and current Colab environment.

## Run locally

The approved synthetic preview is running at `http://localhost:8000/?demo=1`. The detector and
classifier have registered weights. A release segmenter is required for the full three-model local
server. See `MODEL.md` and `docs/EVALUATION.md` for qualification and experimental results.

Use Python 3.10–3.13 and Git LFS. The Windows CPU path uses PyTorch 2.15.0, TorchVision
0.29.2 and MONAI 1.6.1. Run from the repository root in PowerShell.

```powershell
python -m venv .venv
$lungscopePython = (Resolve-Path .venv\Scripts\python.exe).Path
& $lungscopePython -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu torchvision==0.29.2+cpu
& $lungscopePython -m pip install -r requirements.txt monai==1.6.1
git lfs checkout
$env:PYTHONPATH = (Resolve-Path src).Path
& $lungscopePython -m uvicorn backend.app:create_app --factory --host 127.0.0.1 --port 8000 --no-access-log
```

A CUDA build can be used for inference when the GPU has at least 12 GiB. The archived detector's full-size
sliding-window inference used about 10.1 GiB on the phantom. The app selects CPU on smaller
devices, and available RAM affects the maximum practical scan size.

Open `http://localhost:8000/`. Use either a ZIP containing one DICOM CT series or select an
`.mhd` header and its referenced `.raw` or `.zraw` together. Select **Analyze scan** and wait
for the results. A finding shows its physical measurements and three aligned panes. Use the
classifier target, plane, slice and opacity controls to explore it. In **Radiologist Review**,
confirm each nodule and enter the reviewer name. If submission flags exam type or clinical risk,
**Open Patient Details** goes to the first missing field. Complete the applicable confirmations,
submit, then choose **Print / Save as PDF**. Press **Ctrl+C** in the server terminal to stop it.

The live server uses the three registered versions from `model_weights/MANIFEST.json`. The
`/api/health` response shows the versions and weight digests. Check the release status in
`MODEL.md` before running live inference. The synthetic dashboard is available at
`http://localhost:8000/?demo=1`. To run the demo without the analysis service, serve the
self-contained page with `python -m http.server 8016 --bind 127.0.0.1 --directory frontend`
and open `http://127.0.0.1:8016/?demo=1`. Once loaded, the demo works with that server stopped.

The validated detector is registered as `epoch03-val151-20261122` and the validated classifier as
`teacher59-epoch03-val412-20261122`. The experimental inference service on port 8001 was stopped
when the user moved heavy workloads to Colab. Its results and weight provenance are in
`docs/EVALUATION.md`.

Uploads, per-scan results and PNG source volumes are stored in `storage/scans/` by default.
Set `LUNGSCOPE_STORAGE_DIR` to use another local directory. To require API authentication,
set `LUNGSCOPE_API_TOKEN` in the process environment and enter the value in the dashboard.
The dashboard keeps the scan and active job IDs in the loopback URL so a reload can resume progress
or reopen a completed case. Enter the token again when reopening an authenticated case.
Patient details and review notes entered in the browser stay in the current page and appear
in the printed report.

## Reproduce training and validation

Use the frozen splits and verified data caches, with `LUNGSCOPE_DATA_DIR` and
`LUNGSCOPE_RUNS_DIR` pointing at the selected data and run roots. Check existing run identity
and Drive receipts before resuming. Use a distinct run name or config for each experiment.

```powershell
python -m lungscope.train.detector --config configs/detector.yaml --weights <archived-model.pt>
python scripts/nodule_experiment.py segmenter --phase trial --run-name seg-none-17 --epochs 3 --updates-per-epoch 256 --device cuda --amp --foreground-prior 0.02 --dice-squared --positive-weight 128 --learning-rate 0.001
python scripts/nodule_experiment.py classifier --phase trial --run-name cls-mix-17 --epochs 3 --updates-per-epoch 256 --recipe mix --device cuda --evaluation-normalization per_crop --balance-exponent 0.5
```

Add `--offline` to a new mix run to use the verified Step 08 augmented set. Use `--phase overfit`
for the respective eight- and 16-case training checks. The experiment runner supports resuming
at a durable epoch boundary. Copy selected release weights and manifests from project Drive and
verify SHA-256 before registration. Intermediate epochs live in the configured run directories
and on Drive for Colab jobs.

For the clean bundle gate, run `python scripts/bundle_check.py --help` and pass a new output
folder, an upload from a frozen validation series, and its series UID. The script verifies the
upload against the frozen series, starts the same loopback server, validates both phantom
formats and the real scan, and records the upload and weight digests.
The held-out evaluation is gated by the matching validation receipt and a durable final-run
ledger. See `docs/EVALUATION.md` for commands, results and gate status.

## Layout

| Path | What |
| --- | --- |
| `src/lungscope/` | library: `io`, `data`, `preprocess`, `measure`, `augment`, `models`, `train`, `eval`, `explain`, `weights`, `pipeline` |
| `backend/` | FastAPI service that turns an upload into a job and a result JSON |
| `frontend/` | one self-contained `index.html`; `reference/dashboard_demo.html` is the visual target |
| `model_weights/` | published weights through Git LFS, with `MANIFEST.json` |
| `scripts/` | download, deployment and guard scripts |
| `tests/stepNN/{local,remote}/` | the gates, one folder per step |
| `configs/`, `splits/`, `docs/` | pipeline configs, frozen split files, licences and notes |
| `data/`, `runs/`, `storage/` | generated and gitignored |

## Working rules

- One gated step at a time, as `MODEL.md` names it.
- Every commit runs `python scripts/precommit_guard.py`; it must print `GUARD OK`.
- Nothing from `data/`, `runs/` or `storage/` is ever committed. Secrets live only in `.env`.
- Active compute runs on Google Colab using `scripts/colab_guard.py`. Persistence is in the
  project Google Drive. `JARVIS.md` is a historical record.

Data credits and terms for LIDC-IDRI, LUNA16 and the MONAI bundle are in
[docs/DATA_LICENSES.md](docs/DATA_LICENSES.md).
