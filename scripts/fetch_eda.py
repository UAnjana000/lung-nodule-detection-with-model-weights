"""Fetch the step 04 tables from the instance and regenerate the EDA report locally (tool).

`docs/EDA.md` is committed, and the step 04 gate checks its figures against the tables -- so the
document must be produced by the same code that reads the same numbers. Transcribing it by hand
would break that link, and did: the first version said "median slice thickness nan mm" because a
`NaN` reached `np.median` (the manifest's `slice_thickness` is empty for the 8 unreadable scans).

Runs on the workstation. It starts the instance, pulls the two parquet files back, pauses
immediately, then regenerates the report from the local copies. The instance time is a few
seconds; the point of the round trip is that the report is built by `lungscope.data.eda` from the
tables rather than from memory.

    python scripts/fetch_eda.py
    python scripts/fetch_eda.py --skip-pull     # rebuild from copies already on disk
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
WORK_DIR = REPO_ROOT / "data" / "work"

# The two artifacts do not live in the same place: `nodules.parquet` is written under the repo
# (`data/`), while the scan manifest is written under the persistent data mount.
REMOTE_TABLES = {
    "nodules.parquet": "/home/lungscope/data/nodules.parquet",
    "scans.parquet": "/home/jl_fs/data/manifests/scans.parquet",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-pull", action="store_true", help="reuse the local copies")
    args = parser.parse_args(argv)

    WORK_DIR.mkdir(parents=True, exist_ok=True)

    # The tables live on the persistent mount, not in the repo, so each is pulled through
    # `idle_guard exec`: that resumes, runs the copy, and always powers the instance back
    # off. A raw `jl scp` would need a running instance and would leave it running.
    if not args.skip_pull:
        for name, remote in REMOTE_TABLES.items():
            done = subprocess.run(  # noqa: S603 - fixed argv
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "idle_guard.py"),
                    "pull",
                    remote,
                    str(WORK_DIR / name),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            print(done.stdout.strip())
            if done.returncode != 0:
                print(done.stderr.strip(), file=sys.stderr)
                return done.returncode

    sys.path.insert(0, str(REPO_ROOT / "src"))
    import pandas as pd

    from lungscope.data.build_nodules import load_nodules
    from lungscope.data.eda import build_report

    nodules_path = WORK_DIR / "nodules.parquet"
    scans_path = WORK_DIR / "scans.parquet"
    for path in (nodules_path, scans_path):
        if not path.is_file():
            print(f"missing {path}; the pull reported success but wrote nothing", file=sys.stderr)
            return 1

    try:
        nodules = load_nodules(nodules_path)
        scans = pd.read_parquet(scans_path)
    except ImportError as exc:
        # pandas raises this from `read_parquet` when neither pyarrow nor fastparquet is
        # installed; the import of pandas itself succeeds. This workstation has no venv, so
        # re-run this script under `uvx`, which supplies the engine without touching the
        # system python.
        print(
            f"cannot rebuild locally: {exc}\n"
            f"The tables are in {WORK_DIR}. Re-run under uvx:\n"
            "  uvx --with pandas --with pyarrow --with pydantic --with pydantic-settings "
            f"--python {sys.executable} python scripts/fetch_eda.py --skip-pull\n"
            "or pull the report the instance produced:\n"
            "  python scripts/idle_guard.py pull /home/lungscope/docs/EDA.md docs/EDA.md",
            file=sys.stderr,
        )
        return 1

    report = build_report(nodules, scans, out=REPO_ROOT / "docs" / "EDA.md")
    print(f"wrote {report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
