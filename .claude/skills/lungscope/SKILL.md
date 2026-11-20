---
name: lungscope
description: Use for any work in the LungScope repository (3D lung nodule detection, segmentation, classification, Grad-CAM dashboard). Always read START.md, MODEL.md, and ENVIRONMENT.md before doing anything, and use the colab-operator skill (and jarvislabs skill only when touching the paused backup filesystem).
---

# LungScope project skill

1. Read `START.md`, then `MODEL.md`, then `ENVIRONMENT.md`. Do not explore the repo blindly; `MODEL.md` has the function map and live task queue ("Resume here").
2. Do only the step or handover stage that `MODEL.md` names, keeping `STEPS.md` gate thresholds unchanged.
3. Active remote compute has moved from JarvisLabs to **Google Colab** (5 TB Google Drive persistent storage via `rclone` + Colab CPU/L4 sessions via `colab` CLI and `.claude/skills/colab-operator/SKILL.md`). Every Colab session must run inside `scripts/colab_guard.py` (create/attach -> run -> stop/unassign in a `finally`).
4. JarvisLabs (`lungscope-l4`, `fs_id 4499`) is **Paused** as a read-only backup until the human explicitly approves deletion after Drive verification. Any JarvisLabs command must go through `python scripts/idle_guard.py`; bare `jl exec` or `jl resume` is forbidden.
5. Never print, log, echo, or commit any secret or token (`.env`, `%APPDATA%\rclone\rclone.conf`, `%USERPROFILE%\colab_token.txt`). Always run `python scripts/precommit_guard.py` before committing (`GUARD OK` required).
6. Before ending a session: verify `colab sessions` and `colab usage` show `0` idle sessions (or record active sessions in `MODEL.md`), and verify JarvisLabs remains `Paused`.
