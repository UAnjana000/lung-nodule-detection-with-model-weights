# Kickoff prompt

1. Unzip. Keep the folder name `lungscope` (the Jarvis instance uses the same name).
2. Save your reference dashboard as `frontend/reference/dashboard_demo.html`.
3. In the folder, run `bash scripts/jarvis_bootstrap.sh` once. It installs the Jarvis Labs CLI and its Claude Code skill and asks for your token itself.
4. Open the folder with Claude Code and paste the block below.
 Paste the same block at the start of every new session; it never changes.

```
You are working in the LungScope repository. You have no memory of earlier sessions and you do not need any.

1. Open START.md and follow it exactly.
2. It will send you to MODEL.md for the current state, then to one step in STEPS.md.
3. Do that one step. Run its gate. Paste the real gate output into MODEL.md.
4. If the gate passes: update MODEL.md, run scripts/precommit_guard.py, commit, tag, then go on to the next step.
5. If the gate fails three times, or anything needs a login, a licence click, money, or a decision: set Status to BLOCKED in MODEL.md, explain, commit, and stop.

Rules that always apply:
- Do not read the whole repository. MODEL.md has the function map. Read only what the step lists.
- Do not change STEPS.md or ARCHITECTURE.md. Do not weaken a gate. Do not invent a number.
- Never print, log or commit anything from .env. Never commit anything under data/, runs/ or storage/.
- Do not open the test split before step 13.
- All GPU work, downloads and gates run on Jarvis Labs as JARVIS.md says, in the remote venv /home/lungscope/.venv. Pause the instance before you stop.
- Before you stop for any reason, MODEL.md must describe exactly where things stand and what the next action is.

Start now with START.md.
```

## What is in the seed

| File | Role |
| --- | --- |
| `START.md` | Entry point. Tells any model to read `MODEL.md` first. |
| `MODEL.md` | Living state: current step, venv, function map, weights, gate log. The model reads this instead of the repo. |
| `STEPS.md` | The plan: 17 gated steps (00–16), each with function contracts and a pass/fail check. |
| `ARCHITECTURE.md` | The design: models, data, conventions, API, frontend, weights registry. |
| `JARVIS.md` | Where things run: filesystem, instance, remote venv, jobs, weights pull-back, cost rules. |
| `.claude/skills/lungscope/SKILL.md` | Project skill Claude Code loads automatically; points it at START.md and JARVIS.md. |
| `scripts/jarvis_bootstrap.sh` | One-time: installs `jl`, its Claude Code skill and an SSH key. |
| `.gitignore`, `.gitattributes`, `.env.example` | Data and secrets stay out of git; published weights go through Git LFS. |

`README.md` and `ENVIRONMENT.md` are written by the model at steps 00, 01 and 16.
