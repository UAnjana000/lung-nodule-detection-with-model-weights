"""Reproduce the published five-arm reader comparison from its archived inputs."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path


REMOTE = "gdrive:lungscope/runs/segmenter/step10-reader-study-v1/xml-reader-v2"
REPORT = "paired-all-five-arms-v1.json"
REPORT_SHA = "8130209f2b0446754b333c561ab6f3bbbceac8c1102e202b91b903fcb16cc5e1"
FROZEN = "gdrive:lungscope/runs/segmenter/segmenter-near-lowrate-pos32-89-v1/epochs/0001/validation-cases.json"
PREFIXES = {
    "retained": "segresnet-original-77a7cafaf4c7",
    "all-readers-original": "segresnet-original-1846c5f91ee7",
    "all-readers-expanded": "segresnet-expanded-6017cffa2b91",
    "majority-forest-original": "majority-forest-original",
    "majority-forest-expanded": "majority-forest-expanded",
}


def require_sha(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=False)
    files = {name: tuple(f"{prefix}-{suffix}.json" for suffix in ("shift0-cases", "shift5-cases", "report"))
             for name, prefix in PREFIXES.items()}
    archived_names = [REPORT, *(name for paths in files.values() for name in paths)]
    listing = work / "drive-files.txt"
    listing.write_text("\n".join(archived_names) + "\n", encoding="utf-8")
    subprocess.run(["rclone", "copy", REMOTE, str(work), "--files-from", str(listing), "--immutable", "--checksum"], check=True)
    frozen = work / "frozen-cases.json"
    subprocess.run(["rclone", "copyto", FROZEN, str(frozen), "--immutable", "--checksum"], check=True)
    require_sha(work / REPORT, REPORT_SHA)
    archived = json.loads((work / REPORT).read_bytes())
    require_sha(frozen, archived["frozen_original_cases_sha256"])

    repo = Path(__file__).resolve().parents[1]
    out = work / "comparison"
    command = [sys.executable, str(repo / "scripts/compare_step10_reader_study.py"),
               "--frozen-cases", str(frozen), "--out", str(out)]
    for name, (center, shifted, report) in files.items():
        arm = archived["arms"][name]
        require_sha(work / report, arm["reader_agreement"]["receipt_sha256"])
        command.extend(("--arm", name, str(work / center), str(work / shifted), arm["model_sha256"],
                        "--reader-report", name, str(work / report)))
    subprocess.run(command, cwd=repo, check=True)
    require_sha(out / "reader-study-paired.json", REPORT_SHA)
    print(f"Archived comparison reproduced byte for byte: {out / 'reader-study-paired.json'}")


if __name__ == "__main__":
    main()
