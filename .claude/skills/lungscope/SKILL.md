---
name: lungscope
description: Use for any work in the LungScope repository (3D lung nodule detection, segmentation, classification, Grad-CAM dashboard). Always read START.md and MODEL.md before doing anything, and use the jarvislabs skill for all GPU work.
---

# LungScope project skill

1. Read `START.md`, then `MODEL.md`. Do not explore the repo; `MODEL.md` has the function map.
2. Do only the step that `MODEL.md` names, as written in `STEPS.md`.
3. All GPU work, data downloads and gate tests that need data or a GPU run on Jarvis Labs, following `JARVIS.md` and the `jarvislabs` skill. Git, `MODEL.md` and commits stay on this machine.
4. Never print, log, upload or commit a token. The Jarvis token lives in the `jl` config file, never in this repo.
5. Before ending a session: no `jl run` left untracked in `MODEL.md`, and every instance either has a running job recorded under Active jobs or is paused.
