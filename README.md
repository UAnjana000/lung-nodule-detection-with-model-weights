# LungScope

LungScope is a 3D lung-nodule detection, segmentation and characterisation system for chest CT: a
MONAI detector finds candidate nodules, a segmenter draws the nodule outline, a classifier decides
solidity (ground-glass, part-solid, solid) and calcification, and a Grad-CAM review dashboard shows
where the classifier looked. It reads a DICOM series or a `.mhd` + `.raw` pair and reports position,
diameter, volume and label per nodule.

**Not for clinical use.** It is a research prototype, it does not diagnose, and it does not give
Fleischner recommendations. Every number it prints needs a radiologist's review.

Start at [START.md](START.md). That file sends you to `MODEL.md` (current state) and then to one
step in `STEPS.md`. `ARCHITECTURE.md` describes the design and `JARVIS.md` where compute and data
live.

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
| `data/`, `runs/`, `storage/` | generated, gitignored; on Jarvis these live under `/home/jl_fs` |

## Working rules

- One gated step at a time, as `MODEL.md` names it.
- Every commit runs `python scripts/precommit_guard.py`; it must print `GUARD OK`.
- Nothing from `data/`, `runs/` or `storage/` is ever committed. Secrets live only in `.env`.
- All GPU work happens on Jarvis Labs, in `/home/lungscope/.venv`, as `JARVIS.md` describes.
