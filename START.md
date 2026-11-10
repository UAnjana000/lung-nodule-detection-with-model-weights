# START HERE

You are building LungScope: a 3D lung-nodule detection, segmentation and characterisation system with a Grad-CAM review dashboard. You do not need any earlier conversation. Everything you need is in four files.

## Read in this order, every session

1. `MODEL.md` — the current state. It tells you which step you are on, what already exists, where the venv is, and what is running. Read all of it.
2. `STEPS.md` — open ONLY the "Operating rules" section and the one step that `MODEL.md` names as current.
3. The files listed under "Read first" in that step. Nothing else.
4. `ARCHITECTURE.md` — only the sections the step points you to.
5. `JARVIS.md` — whenever the step needs a GPU, data or a gate run. All of that happens on Jarvis Labs.

Do not scan the repository to work out what exists. `MODEL.md` has a function map for that. If `MODEL.md` and the code disagree, fix `MODEL.md` first, then continue.

## The loop

1. Read `MODEL.md`. Find `Current step`.
2. If `Status` is `BLOCKED`, stop and show the human the blocker. Do nothing else.
3. If `Active jobs` lists a running job, check it with `jl run logs <run_id> --tail 50` before starting anything new. If `Compute` shows the instance paused and the step needs it, `jl resume` it and update the machine id.
4. Do the current step exactly as `STEPS.md` describes.
5. Run the step's gate. Paste the real output into `MODEL.md`.
6. Gate passed: update `MODEL.md`, commit, tag, set `Current step` to the next one.
7. Gate failed: fix and rerun. After 3 failed attempts set `Status: BLOCKED`, describe the failure in `MODEL.md`, commit, stop.

One step per loop. Never start step N+1 while step N's gate has not passed.
