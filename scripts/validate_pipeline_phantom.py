"""Run the original Step 13 phantom through both supported formats."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bundle_check import _phantom_report
from make_phantom import make_phantom

from lungscope.pipeline.infer import Pipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    input_dir = out / "phantom"
    truth = make_phantom(input_dir)
    pipeline = Pipeline.load(args.device)
    mhd = pipeline.analyze_scan(input_dir / "phantom.mhd", out / "mhd", progress=print).model_dump()
    dicom = pipeline.analyze_scan(input_dir / "dicom", out / "dicom", progress=print).model_dump()
    report = {
        "weights_sha256": mhd["weights_sha256"], "counts": {"mhd": len(mhd["nodules"]), "dicom": len(dicom["nodules"])},
        **_phantom_report(mhd, dicom, truth),
    }
    (out / "phantom_receipt.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report), flush=True)
    return 0 if report["phantom_geometry"] and report["dicom_mhd_agreement"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
