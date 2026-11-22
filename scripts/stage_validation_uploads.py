"""Fetch five deterministic public validation CTs and package them as DICOM uploads."""

from __future__ import annotations

import argparse
import json
import os
import zipfile
from pathlib import Path

import pandas as pd

from download_lidc import _count_dcm, _download_series_batch, _preferred_sources, _series_frame
from lungscope.data.detector_shards import sha256_file
from lungscope.data.splits import load_split
from lungscope.io.load import load_scan


def _local_path(path: Path) -> Path:
    absolute = str(path.absolute())
    if os.name == "nt" and not absolute.startswith("\\\\?\\"):
        return Path("\\\\?\\" + absolute)
    return Path(absolute)


def stage(source: Path, output: Path) -> None:
    patients = set(load_split("val").patient_id.astype(str))
    scans = pd.read_parquet(source)
    scans = scans[scans.patient_id.astype(str).isin(patients) & scans.readable.fillna(False) & (scans.format == "dicom")]
    scans = scans.sort_values(["patient_id", "series_uid"]).drop_duplicates("series_uid").head(5).copy()
    if len(scans) != 5:
        raise ValueError("the frozen manifest must contain at least five readable validation DICOM scans")
    output.mkdir(parents=True, exist_ok=True)
    dicom = output / "dicom"
    dicom.mkdir(exist_ok=True)
    client, index = _series_frame()
    wanted = {str(row.series_uid) for row in scans.itertuples()}
    available = {
        str(row.SeriesInstanceUID): (dicom / row.PatientID / row.StudyInstanceUID / row.SeriesInstanceUID, row.instanceCount)
        for row in index.itertuples() if str(row.SeriesInstanceUID) in wanted
    }
    if set(available) != wanted:
        raise ValueError("the installed IDC index lacks part of the chosen validation cohort")
    missing = [uid for uid, (path, files) in available.items() if _count_dcm(path) < files]
    if missing:
        for mirror in _preferred_sources():
            _download_series_batch(client, missing, dicom, mirror)
            missing = [uid for uid, (path, files) in available.items() if _count_dcm(path) < files]
            if not missing:
                break
        if missing:
            raise IOError(f"{len(missing)} selected validation series were incompletely downloaded")
    artifacts = []
    for offset, row in enumerate(scans.itertuples(), 1):
        uid = str(row.series_uid)
        original, files = available[uid]
        folder = _local_path(original)
        scan = load_scan(folder)
        if scan.series_uid != uid:
            raise ValueError("downloaded DICOM identifies a different series")
        archive = output / f"validation-{offset:02d}.zip"
        if not archive.exists():
            with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as out:
                for index, file in enumerate(sorted(folder.glob("*.dcm")), 1):
                    out.write(file, f"slice-{index:04d}.dcm")
        artifacts.append({
            "series_uid": uid, "file": archive.name, "bytes": archive.stat().st_size, "sha256": sha256_file(archive),
            "source_shape_zyx": scan.shape_zyx, "source_spacing_xyz": scan.spacing_xyz, "dicom_files": int(files),
        })
        print(f"VALIDATION_UPLOAD {offset}/5 {archive.name} {scan.shape_zyx} {archive.stat().st_size} bytes", flush=True)
    scans["path"] = [str(_local_path(available[str(uid)][0])) for uid in scans.series_uid]
    scans.to_parquet(output / "scans.parquet", index=False)
    (output / "upload_manifest.json").write_text(json.dumps({
        "split": "val", "idc_version": client.get_idc_version(), "source_manifest_sha256": sha256_file(source),
        "files": artifacts,
    }, indent=2) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    stage(args.manifest, args.out)


if __name__ == "__main__":
    main()
