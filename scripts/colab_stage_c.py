"""Stage C + Gate 06 on Google Colab CPU: rescue unpack, raw fetch, parallel cache build, Drive archive, and Gate 06.

Obeys STEPS.md Rule 12 (tiny set of phantom + 5 real scans verified before full download),
never touches the test split (`splits/test.csv`), builds both Step 06 caches across CPU
workers using the exact `lungscope.preprocess.pipeline` functions, verifies consistency
with `build_cache`/`build_detector_cache`, runs `scripts/colab_gate.sh 06`, and archives
sharded `.tar` caches to `gdrive:lungscope/caches/` with byte-count verification and `--resume`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

RCLONE_CFG = "/root/.config/rclone/rclone.conf"
EXPECTED_RESCUE_SHA = "13f3326841158161da0c07e2e1af1d25208fe104247752f0e4cd2a25a416314d"
TCIA_XML_URL = "https://www.cancerimagingarchive.net/wp-content/uploads/LIDC-XML-only.zip"


def _run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    res = subprocess.run(cmd, text=True, capture_output=True)
    if check and res.returncode != 0:
        raise RuntimeError(f"command failed ({res.returncode}): {' '.join(cmd)}\n{res.stderr}\n{res.stdout}")
    return res


def _rclone(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return _run(["rclone", *args, "--config", RCLONE_CFG], check=check)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _remote_exists(remote_path: str) -> bool:
    res = _rclone("lsf", remote_path, check=False)
    return res.returncode == 0 and bool(res.stdout.strip())


def _dir_stats(directory: Path) -> tuple[int, int]:
    if not directory.is_dir():
        return 0, 0
    files = [p for p in directory.rglob("*") if p.is_file()]
    return len(files), sum(p.stat().st_size for p in files)


def step1_unpack_and_rewrite_manifests(data_dir: Path, repo_root: Path) -> None:
    print("== [Stage C 1/6] Unpacking rescued JarvisLabs manifests & 2,647 consensus masks ==", flush=True)
    tmp_tar = Path("/tmp/jl_derived_rescue.tar")
    if tmp_tar.is_file() and _sha256(tmp_tar) == EXPECTED_RESCUE_SHA:
        print("  rescue tar already in /tmp with the expected sha256; skipping Drive copy", flush=True)
    else:
        _rclone("copy", "gdrive:lungscope/rescue/jl_derived_rescue.tar", "/tmp/", "--drive-chunk-size", "64M")
    got_sha = _sha256(tmp_tar)
    if got_sha != EXPECTED_RESCUE_SHA:
        raise RuntimeError(f"rescue tar sha256 mismatch: got {got_sha}, expected {EXPECTED_RESCUE_SHA}")

    extract_root = data_dir.parent
    extract_root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tmp_tar, "r") as tf:
        try:
            tf.extractall(extract_root, filter="data")
        except TypeError:
            tf.extractall(extract_root)
    tmp_tar.unlink(missing_ok=True)

    mask_files, mask_bytes = _dir_stats(data_dir / "processed" / "masks")
    manifest_files, _ = _dir_stats(data_dir / "manifests")
    print(f"  unpacked masks={mask_files} ({mask_bytes:,} B), manifests={manifest_files}", flush=True)
    if mask_files != 2647:
        raise RuntimeError(f"expected 2647 consensus masks, found {mask_files}")

    import pandas as pd

    old_prefix = "/home/jl_fs/data"
    new_prefix = str(data_dir)

    scans_path = data_dir / "manifests" / "scans.parquet"
    scans = pd.read_parquet(scans_path)
    for col in ("path", "xml_path"):
        if col in scans.columns:
            scans[col] = scans[col].map(
                lambda v: v.replace(old_prefix, new_prefix, 1) if isinstance(v, str) and v.startswith(old_prefix) else v
            )
    scans.to_parquet(scans_path, index=False)

    nodules_src = data_dir / "nodules.parquet"
    if not nodules_src.is_file():
        raise FileNotFoundError(f"missing {nodules_src} in rescue archive")
    nodules = pd.read_parquet(nodules_src)
    nodules["mask_path"] = nodules["mask_path"].map(
        lambda v: v.replace(old_prefix, new_prefix, 1) if isinstance(v, str) and v.startswith(old_prefix) else v
    )
    nodules.to_parquet(nodules_src, index=False)

    repo_nodules = repo_root / "data" / "nodules.parquet"
    if nodules_src.resolve() != repo_nodules.resolve():
        repo_nodules.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(nodules_src, repo_nodules)

    from lungscope.data.splits import assert_no_leakage
    from lungscope.settings import reload_settings

    reload_settings()
    assert_no_leakage()
    print(f"  manifests rewritten to {new_prefix} and assert_no_leakage() PASSED", flush=True)


def step2_fetch_aux_and_tiny_set(data_dir: Path, repo_root: Path) -> None:
    print("== [Stage C 2/6] Fetching MONAI bundle, LIDC XMLs, phantom, and 5-scan tiny set ==", flush=True)
    # 1. LIDC XML archive (8.62 MB) for Step 08 remote original-XML gate
    xml_dir = data_dir / "raw" / "lidc_idri_xml"
    if _dir_stats(xml_dir)[0] < 100:
        xml_zip = Path("/tmp/LIDC-XML-only.zip")
        if _remote_exists("gdrive:lungscope/rescue/LIDC-XML-only.zip"):
            _rclone("copy", "gdrive:lungscope/rescue/LIDC-XML-only.zip", "/tmp/")
        else:
            req = urllib.request.Request(TCIA_XML_URL, headers={"User-Agent": "lungscope/0.1"})
            with urllib.request.urlopen(req, timeout=180) as resp, xml_zip.open("wb") as out:
                shutil.copyfileobj(resp, out)
            _rclone("copy", str(xml_zip), "gdrive:lungscope/rescue/")
        xml_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(xml_zip, "r") as zf:
            zf.extractall(xml_dir)
        xml_zip.unlink(missing_ok=True)
    print(f"  LIDC XML files present: {_dir_stats(xml_dir)[0]}", flush=True)

    # 2. MONAI bundle (preserve rescued 534-series bundle_train_series.txt)
    saved_bundle_txt = (data_dir / "manifests" / "bundle_train_series.txt").read_bytes()
    bundle_dir = data_dir / "bundles" / "lung_nodule_ct_detection"
    if not (bundle_dir / "models" / "model.pt").is_file() and not (bundle_dir / "model.pt").is_file():
        if _remote_exists("gdrive:lungscope/rescue/bundles.tar.gz"):
            _rclone("copy", "gdrive:lungscope/rescue/bundles.tar.gz", "/tmp/")
            with tarfile.open("/tmp/bundles.tar.gz", "r:gz") as tf:
                try:
                    tf.extractall(data_dir, filter="data")
                except TypeError:
                    tf.extractall(data_dir)
            Path("/tmp/bundles.tar.gz").unlink(missing_ok=True)
        else:
            subprocess.run([sys.executable, str(repo_root / "scripts" / "download_bundle.py")], check=True)
            with tarfile.open("/tmp/bundles.tar.gz", "w:gz") as tf:
                tf.add(data_dir / "bundles", arcname="bundles")
            _rclone("copy", "/tmp/bundles.tar.gz", "gdrive:lungscope/rescue/", "--drive-chunk-size", "64M")
            Path("/tmp/bundles.tar.gz").unlink(missing_ok=True)
    (data_dir / "manifests" / "bundle_train_series.txt").write_bytes(saved_bundle_txt)

    # 3. Synthetic phantom
    phantom_dir = repo_root / "data" / "fixtures" / "phantom"
    subprocess.run(
        [sys.executable, str(repo_root / "scripts" / "make_phantom.py"), "--out", str(phantom_dir)],
        check=True,
    )

    # 4. Tiny set: 5 real readable train/val LIDC scans verified with load_scan() before full fetch
    import pandas as pd
    from idc_index import IDCClient
    from lungscope.data.splits import load_split
    from lungscope.io.load import load_scan

    phantom_scan = load_scan(phantom_dir / "phantom.mhd")
    print(f"  phantom verified: shape={phantom_scan.shape_zyx} spacing={phantom_scan.spacing_xyz}", flush=True)

    scans = pd.read_parquet(data_dir / "manifests" / "scans.parquet")
    tv_patients = set(load_split("train")["patient_id"].astype(str)) | set(load_split("val")["patient_id"].astype(str))
    readable_tv = (
        scans[(scans["patient_id"].astype(str).isin(tv_patients)) & (scans["readable"].astype(bool))]
        .groupby("series_uid", sort=True)
        .first()
        .reset_index()
    )
    tiny_rows = readable_tv.head(5)
    lidc_root = data_dir / "raw" / "lidc_idri"
    lidc_root.mkdir(parents=True, exist_ok=True)
    client = IDCClient()
    client.download_dicom_series(
        seriesInstanceUID=tiny_rows["series_uid"].astype(str).tolist(),
        downloadDir=str(lidc_root),
        dirTemplate="%PatientID/%StudyInstanceUID/%SeriesInstanceUID",
        quiet=True,
        show_progress_bar=False,
    )
    for row in tiny_rows.itertuples():
        s = load_scan(Path(str(row.path)))
        if s.shape_zyx[0] != int(row.n_slices):
            raise RuntimeError(f"tiny-set slice mismatch for {row.series_uid}: {s.shape_zyx[0]} != {row.n_slices}")
    print("  tiny set PASSED: phantom + 5 real LIDC scans loaded with exact slice counts", flush=True)


def _count_dcm(folder: Path) -> int:
    if not folder.is_dir():
        return 0
    return sum(1 for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".dcm")


DETECTOR_FILES_PER_SHARD = 40


def step3_download_train_val_lidc(
    data_dir: Path,
    *,
    det_dir: Path | None = None,
    nodules_complete: bool = False,
    only_uids: set[str] | None = None,
) -> None:
    print("== [Stage C 3/6] Batch-downloading train+val LIDC-IDRI series (test split untouched) ==", flush=True)
    import pandas as pd
    from idc_index import IDCClient
    from lungscope.data.splits import load_split

    scans = pd.read_parquet(data_dir / "manifests" / "scans.parquet")
    tv_patients = set(load_split("train")["patient_id"].astype(str)) | set(load_split("val")["patient_id"].astype(str))
    tv_scans = (
        scans[scans["patient_id"].astype(str).isin(tv_patients)]
        .groupby("series_uid", sort=True)
        .first()
        .reset_index()
    )
    readable_rows = tv_scans[tv_scans["readable"].astype(bool)]
    if only_uids is not None:
        readable_rows = readable_rows[readable_rows["series_uid"].astype(str).isin(only_uids)]
    lidc_root = data_dir / "raw" / "lidc_idri"
    lidc_root.mkdir(parents=True, exist_ok=True)

    todo: list[tuple[str, Path, int]] = []
    for row in readable_rows.itertuples():
        uid = str(row.series_uid)
        if nodules_complete and det_dir is not None:
            if (det_dir / f"{uid}.nii.gz").is_file() and (det_dir / f"{uid}.boxes.json").is_file():
                continue
        p = Path(str(row.path))
        expected = int(row.n_slices or 0)
        if _count_dcm(p) < expected:
            todo.append((uid, p, expected))

    print(f"  readable train+val series: {len(readable_rows)} total, {len(todo)} need download", flush=True)
    if not todo:
        return

    client = IDCClient()
    batch_size = 60
    t0 = time.time()
    n_batches = math.ceil(len(todo) / batch_size)
    for b_idx in range(n_batches):
        chunk = todo[b_idx * batch_size : (b_idx + 1) * batch_size]
        uids = [u for u, _, _ in chunk]
        client.download_dicom_series(
            seriesInstanceUID=uids,
            downloadDir=str(lidc_root),
            dirTemplate="%PatientID/%StudyInstanceUID/%SeriesInstanceUID",
            quiet=True,
            show_progress_bar=False,
        )
        elapsed = time.time() - t0
        done_n = min((b_idx + 1) * batch_size, len(todo))
        print(
            f"  [batch {b_idx + 1}/{n_batches}] {done_n}/{len(todo)} series fetched ({elapsed:.1f}s elapsed)",
            flush=True,
        )

    # Verify and retry any short folders individually
    short = [(u, p, exp) for u, p, exp in todo if _count_dcm(p) < exp]
    if short:
        print(f"  retrying {len(short)} incomplete series individually...", flush=True)
        for uid, p, exp in short:
            client.download_dicom_series(
                seriesInstanceUID=[uid],
                downloadDir=str(lidc_root),
                dirTemplate="%PatientID/%StudyInstanceUID/%SeriesInstanceUID",
                quiet=True,
                show_progress_bar=False,
            )
            got = _count_dcm(p)
            if got < exp:
                print(f"  WARN {uid}: got {got}/{exp} slices", flush=True)


def _process_one_series(task: dict) -> dict:
    """Worker: load scan ONCE and write both its nodule .npz crops and detector .nii.gz + .boxes.json."""
    import numpy as np
    import pandas as pd
    from lungscope.config import get_config
    from lungscope.io.load import load_scan
    from lungscope.preprocess.pipeline import (
        _cache_is_complete,
        _mask_scan,
        _ras_geometry,
        _write_nifti,
        _write_nodule,
        boxes_for_series,
        crop_at,
        load_mask_npz,
        nodule_cache_path,
    )

    config = get_config()
    det_dir = config.cache_dir("detector")
    nod_dir = config.cache_dir("nodule")
    series_uid = task["series_uid"]
    patient_id = task["patient_id"]
    split = task["split"]
    scan_path = Path(task["path"])
    nod_rows = task["nodules"]

    nii_path = det_dir / f"{series_uid}.nii.gz"
    boxes_path = det_dir / f"{series_uid}.boxes.json"
    det_done = nii_path.is_file() and boxes_path.is_file()
    detector_only = bool(task.get("detector_only"))
    pending_nods = [] if detector_only else [
        r for r in nod_rows if not _cache_is_complete(nodule_cache_path(r["nodule_uid"]))
    ]

    if det_done and not pending_nods:
        return {"series_uid": series_uid, "det": "skipped", "nod_written": 0, "nod_unrep": 0, "nod_failed": 0}

    try:
        scan = load_scan(scan_path)
    except Exception as exc:  # noqa: BLE001
        return {
            "series_uid": series_uid,
            "det": f"failed:{type(exc).__name__}",
            "nod_written": 0,
            "nod_unrep": 0,
            "nod_failed": len(pending_nods),
        }

    det_status = "skipped"
    if not det_done:
        try:
            import nibabel as nib

            nib.openers.Opener.default_compresslevel = 1
            array, affine = _ras_geometry(scan, config.bundle_spacing_xyz)
            stored_affine = _write_nifti(nii_path, array, affine)
            sub_df = pd.DataFrame(nod_rows) if nod_rows else pd.DataFrame(columns=["series_uid"])
            boxes = boxes_for_series(sub_df, series_uid, stored_affine) if len(sub_df) else []
            boxes_path.write_text(
                json.dumps(
                    {
                        "series_uid": series_uid,
                        "patient_id": patient_id,
                        "split": split,
                        "spacing_xyz": list(config.bundle_spacing_xyz),
                        "axcodes": config.bundle_axcodes,
                        "box_mode": config.box_mode,
                        "window": list(config.bundle_window),
                        "shape_xyz": [int(v) for v in np.asarray(array.shape, dtype=int)[::-1]],
                        "boxes": boxes,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            det_status = "written"
        except Exception as exc:  # noqa: BLE001
            det_status = f"failed:{type(exc).__name__}:{exc}"

    nod_written = nod_unrep = nod_failed = 0
    nod_dir.mkdir(parents=True, exist_ok=True)
    for r in pending_nods:
        mpath = Path(str(r["mask_path"]))
        if not mpath.is_file():
            nod_failed += 1
            continue
        try:
            mask, m_affine, m_spacing = load_mask_npz(mpath)
            mask_scan = _mask_scan(mask, m_affine, m_spacing, series_uid)
            center = (float(r["center_x_mm"]), float(r["center_y_mm"]), float(r["center_z_mm"]))
            image_roi = crop_at(scan, center, config.nodule_size_vox, config.nodule_spacing_xyz)
            mask_roi = crop_at(
                mask_scan, center, config.nodule_size_vox, config.nodule_spacing_xyz, is_mask=True
            )
            if not bool(np.asarray(mask_roi.array, dtype=np.int16).any()):
                nod_unrep += 1
                continue
            row_ns = SimpleNamespace(**r)
            _write_nodule(
                nodule_cache_path(r["nodule_uid"]),
                image_roi,
                mask_roi,
                row_ns,
                split,
                compress_level=config.compress_level,
            )
            nod_written += 1
        except Exception:  # noqa: BLE001
            nod_failed += 1

    return {
        "series_uid": series_uid,
        "det": det_status,
        "nod_written": nod_written,
        "nod_unrep": nod_unrep,
        "nod_failed": nod_failed,
    }


def step4_build_caches(data_dir: Path, workers: int) -> None:
    print(f"== [Stage C 4/6] Building Step 06 nodule & detector caches ({workers} workers) ==", flush=True)
    import pandas as pd
    from lungscope.config import get_config
    from lungscope.data.splits import load_split
    from lungscope.preprocess.build_cache import report
    from lungscope.preprocess.pipeline import build_cache, build_detector_cache, load_nodules

    config = get_config()
    config.cache_dir("nodule").mkdir(parents=True, exist_ok=True)
    config.cache_dir("detector").mkdir(parents=True, exist_ok=True)

    manifest = pd.read_parquet(data_dir / "manifests" / "scans.parquet")
    nodules = load_nodules()

    nod_by_series: dict[str, list[dict]] = {}
    keep_cols = [
        "nodule_uid",
        "patient_id",
        "series_uid",
        "diameter_mm",
        "volume_mm3",
        "n_readers",
        "solidity",
        "calcification",
        "mask_path",
        "center_x_mm",
        "center_y_mm",
        "center_z_mm",
    ]
    for uid, grp in nodules.groupby("series_uid"):
        nod_by_series[str(uid)] = grp[keep_cols].to_dict(orient="records")

    tasks: list[dict] = []
    for split in ("train", "val"):
        pts = set(load_split(split)["patient_id"].astype(str))
        sub = manifest[manifest["patient_id"].astype(str).isin(pts)]
        for series_uid, grp in sorted(sub.groupby("series_uid")):
            first = grp.iloc[0]
            tasks.append(
                {
                    "series_uid": str(series_uid),
                    "patient_id": str(first["patient_id"]),
                    "split": split,
                    "path": str(first["path"]),
                    "nodules": nod_by_series.get(str(series_uid), []),
                }
            )

    t0 = time.time()
    done = det_w = det_f = nod_w = nod_u = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_process_one_series, t) for t in tasks]
        for fut in as_completed(futures):
            res = fut.result()
            done += 1
            if res["det"] == "written":
                det_w += 1
            elif str(res["det"]).startswith("failed"):
                det_f += 1
            nod_w += res["nod_written"]
            nod_u += res["nod_unrep"]
            if done % 50 == 0 or done == len(tasks):
                elapsed = time.time() - t0
                print(
                    f"  [{done}/{len(tasks)}] det_written={det_w} det_failed={det_f} "
                    f"nod_written={nod_w} unrep={nod_u} ({elapsed:.1f}s)",
                    flush=True,
                )

    # Run canonical single-thread pass to verify 0 remaining items (skips existing in ~2s)
    for split in ("train", "val"):
        build_cache(split)
        build_detector_cache(split)
    report()


def upload_one(spath: Path, remote_dir: str) -> None:
    """Copy one shard, waiting out the shared rclone Drive per-minute cap.

    A 403 from the shared client clears itself after a minute. rclone's own
    3-attempt burst spends that wait inside one attempt and then gives up,
    which used to tear the VM down. Retry here, one shard at a time, so a
    finished shard stays on Drive and the next minute gets a new try.
    """
    destination = f"{remote_dir}/shards/{spath.name}"
    for attempt in range(1, 31):
        proc = subprocess.run(
            [
                "rclone",
                "copyto",
                str(spath),
                destination,
                "--config",
                RCLONE_CFG,
                "--drive-chunk-size",
                "128M",
                "--retries",
                "1",
                "--low-level-retries",
                "2",
                "--tpslimit",
                "2",
            ],
            text=True,
            capture_output=True,
        )
        if proc.returncode == 0:
            print(f"    uploaded {spath.name} ({spath.stat().st_size:,} B)", flush=True)
            spath.unlink(missing_ok=True)
            return
        detail = (proc.stderr or proc.stdout or "").strip().splitlines()
        line = detail[-1][:240] if detail else f"exit {proc.returncode}"
        rate_limited = "403" in (proc.stderr or "") or "rateLimit" in (proc.stderr or "")
        wait = 60 if rate_limited else min(180, 20 * attempt)
        print(
            f"    {spath.name} attempt {attempt}/30 failed; sleeping {wait}s; {line}",
            flush=True,
        )
        time.sleep(wait)
    raise RuntimeError(f"gave up uploading {spath.name} after 30 attempts")


def _remote_shard_sizes(remote_dir: str) -> dict[str, int]:
    """``shard_NNN.tar`` -> byte size for shards already on Drive."""
    existing: dict[str, int] = {}
    listed = _rclone(
        "lsf", f"{remote_dir}/shards", "--format", "ps", "--separator", ";", check=False
    )
    if listed.returncode != 0:
        return existing
    for line in listed.stdout.splitlines():
        if ";" not in line:
            continue
        name, size_text = line.strip().split(";", 1)
        if size_text.isdigit():
            existing[name] = int(size_text)
    return existing


def canonical_detector_filenames(data_dir: Path) -> list[str]:
    """The 1,714 detector filenames in the same order ``_archive_sharded`` cuts shards.

    ``_archive_sharded`` sorts the directory listing. That order is the sorted
    filenames ``{series_uid}.boxes.json`` and ``{series_uid}.nii.gz`` of the 857
    readable train/val series. Building the list from the manifest means a resume
    can name ``shard_NNN.tar`` without downloading the shards already on Drive.
    """
    import pandas as pd
    from lungscope.data.splits import load_split

    scans = pd.read_parquet(data_dir / "manifests" / "scans.parquet")
    patients = set(load_split("train")["patient_id"].astype(str)) | set(
        load_split("val")["patient_id"].astype(str)
    )
    rows = (
        scans[scans["patient_id"].astype(str).isin(patients)]
        .groupby("series_uid", sort=True)
        .first()
        .reset_index()
    )
    readable = rows[rows["readable"].astype(bool)]
    names: list[str] = []
    for uid in readable["series_uid"].astype(str):
        names.append(f"{uid}.boxes.json")
        names.append(f"{uid}.nii.gz")
    names.sort()
    if len(names) != 1714:
        raise RuntimeError(f"canonical detector list has {len(names)} names, expected 1714")
    return names


def _series_uid_of_cache_name(name: str) -> str:
    if name.endswith(".nii.gz"):
        return name[: -len(".nii.gz")]
    if name.endswith(".boxes.json"):
        return name[: -len(".boxes.json")]
    raise ValueError(f"not a detector cache filename: {name}")


def _build_detector_only(data_dir: Path, series_uids: set[str], workers: int) -> None:
    """Write detector files for ``series_uids`` only. Nodule crops are already on Drive."""
    import pandas as pd
    from lungscope.config import get_config
    from lungscope.data.splits import load_split
    from lungscope.preprocess.pipeline import load_nodules

    config = get_config()
    config.cache_dir("detector").mkdir(parents=True, exist_ok=True)
    manifest = pd.read_parquet(data_dir / "manifests" / "scans.parquet")
    nodules = load_nodules()
    keep_cols = [
        "nodule_uid",
        "patient_id",
        "series_uid",
        "diameter_mm",
        "volume_mm3",
        "n_readers",
        "solidity",
        "calcification",
        "mask_path",
        "center_x_mm",
        "center_y_mm",
        "center_z_mm",
    ]
    nod_by_series = {
        str(uid): grp[keep_cols].to_dict(orient="records")
        for uid, grp in nodules.groupby("series_uid")
    }
    split_of: dict[str, str] = {}
    for split in ("train", "val"):
        patients = set(load_split(split)["patient_id"].astype(str))
        sub = manifest[manifest["patient_id"].astype(str).isin(patients)]
        for uid in sub["series_uid"].astype(str):
            split_of.setdefault(uid, split)

    tasks = []
    for uid, grp in manifest.groupby("series_uid"):
        uid = str(uid)
        if uid not in series_uids:
            continue
        first = grp.iloc[0]
        tasks.append(
            {
                "series_uid": uid,
                "patient_id": str(first["patient_id"]),
                "split": split_of.get(uid, "train"),
                "path": str(first["path"]),
                "nodules": nod_by_series.get(uid, []),
                "detector_only": True,
            }
        )
    if len(tasks) != len(series_uids):
        missing = series_uids - {t["series_uid"] for t in tasks}
        raise RuntimeError(f"{len(missing)} series are not in the manifest: {sorted(missing)[:3]}")

    print(f"  building detector files for {len(tasks)} series ({workers} workers)", flush=True)
    t0 = time.time()
    failed: list[str] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_process_one_series, task) for task in tasks]
        for done, fut in enumerate(as_completed(futures), start=1):
            result = fut.result()
            if str(result["det"]).startswith("failed"):
                failed.append(f"{result['series_uid']}:{result['det']}")
            if done % 25 == 0 or done == len(tasks):
                print(f"  [{done}/{len(tasks)}] detector files ({time.time() - t0:.1f}s)", flush=True)
    if failed:
        raise RuntimeError(f"{len(failed)} series failed: {failed[:5]}")


def finish_missing_detector_shards(data_dir: Path, det_dir: Path, workers: int) -> None:
    """Upload only the detector shards Drive does not already have.

    Shard ``i`` is always filenames ``[i*40 : (i+1)*40]`` of the canonical
    1,714-name list. The local directory is never used to number shards, so a
    partial directory cannot rename ``shard_028.tar`` onto a different slice.
    ``restore_sharded_cache`` is not called.
    """
    remote = "gdrive:lungscope/caches/detector"
    names = canonical_detector_filenames(data_dir)
    n_shards = math.ceil(len(names) / DETECTOR_FILES_PER_SHARD)
    existing = _remote_shard_sizes(remote)
    missing = [
        index
        for index in range(n_shards)
        if existing.get(f"shard_{index:03d}.tar", 0) <= 1024
    ]
    print(
        f"== detector shards on Drive: {n_shards - len(missing)}/{n_shards}; missing {missing} ==",
        flush=True,
    )
    if missing:
        slices = {
            index: names[index * DETECTOR_FILES_PER_SHARD : (index + 1) * DETECTOR_FILES_PER_SHARD]
            for index in missing
        }
        needed = {_series_uid_of_cache_name(name) for chunk in slices.values() for name in chunk}
        print(f"  series in the missing slices: {len(needed)}", flush=True)
        step3_download_train_val_lidc(data_dir, only_uids=needed)
        _build_detector_only(data_dir, needed, workers)
        det_dir.mkdir(parents=True, exist_ok=True)
        stage = Path("/tmp/cache_shards")
        shutil.rmtree(stage, ignore_errors=True)
        stage.mkdir(parents=True, exist_ok=True)
        for index in missing:
            chunk = slices[index]
            absent = [name for name in chunk if not (det_dir / name).is_file()]
            if absent:
                raise RuntimeError(f"shard_{index:03d}.tar is missing local files: {absent[:5]}")
            shard_path = stage / f"shard_{index:03d}.tar"
            with tarfile.open(shard_path, "w") as handle:
                for name in chunk:
                    handle.add(det_dir / name, arcname=name)
            upload_one(shard_path, remote)
        shutil.rmtree(stage, ignore_errors=True)

    existing = _remote_shard_sizes(remote)
    still_missing = [
        index
        for index in range(n_shards)
        if existing.get(f"shard_{index:03d}.tar", 0) <= 1024
    ]
    if still_missing:
        raise RuntimeError(f"detector shards still missing after upload: {still_missing}")
    remote_info = json.loads(_rclone("size", f"{remote}/shards", "--json").stdout)
    expected_bytes = sum(existing[f"shard_{index:03d}.tar"] for index in range(n_shards))
    if int(remote_info["count"]) != n_shards or int(remote_info["bytes"]) != expected_bytes:
        raise RuntimeError(
            f"detector byte check failed: remote={remote_info} "
            f"expected count={n_shards} bytes={expected_bytes}"
        )
    meta = {
        "cache": "detector",
        "raw_files": len(names),
        "n_shards": n_shards,
        "tar_bytes": expected_bytes,
        "files_per_shard": DETECTOR_FILES_PER_SHARD,
    }
    meta_path = Path("/tmp/detector_meta.json")
    ready_path = Path("/tmp/READY")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    ready_path.write_text("ok\n", encoding="utf-8")
    _rclone("copy", str(meta_path), f"{remote}/")
    _rclone("copy", str(ready_path), f"{remote}/")
    meta_path.unlink(missing_ok=True)
    ready_path.unlink(missing_ok=True)
    print(
        f"  VERIFIED detector on Drive: {n_shards} shards, {expected_bytes:,} tar bytes",
        flush=True,
    )


def _archive_sharded(cache_dir: Path, remote_dir: str, files_per_shard: int) -> dict:
    all_files = sorted(p for p in cache_dir.iterdir() if p.is_file())
    total_files = len(all_files)
    total_bytes = sum(p.stat().st_size for p in all_files)
    n_shards = math.ceil(total_files / files_per_shard)
    print(
        f"  archiving {cache_dir.name}: {total_files} files ({total_bytes:,} B) -> {n_shards} shards at {remote_dir}",
        flush=True,
    )

    tmp_stage = Path("/tmp/cache_shards")
    shutil.rmtree(tmp_stage, ignore_errors=True)
    tmp_stage.mkdir(parents=True, exist_ok=True)

    # Check which shards already exist remotely so interrupted runs resume cleanly
    existing_remote: dict[str, int] = {}
    lsf_res = _rclone("lsf", f"{remote_dir}/shards", "--format", "ps", "--separator", ";", check=False)
    if lsf_res.returncode == 0:
        for line in lsf_res.stdout.splitlines():
            if ";" in line:
                nm, sz_s = line.strip().split(";", 1)
                if sz_s.isdigit():
                    existing_remote[nm] = int(sz_s)

    shard_meta: list[dict] = []

    for idx in range(n_shards):
        chunk = all_files[idx * files_per_shard : (idx + 1) * files_per_shard]
        sname = f"shard_{idx:03d}.tar"
        if existing_remote.get(sname, 0) > 1024:
            rbytes = existing_remote[sname]
            shard_meta.append({"name": sname, "bytes": rbytes, "sha256": "remote_verified", "files": len(chunk)})
            print(f"    shard {sname} ({rbytes:,} B) already on Drive; skipping", flush=True)
            continue
        spath = tmp_stage / sname
        with tarfile.open(spath, "w") as tf:
            for f in chunk:
                tf.add(f, arcname=f.name)
        sbytes = spath.stat().st_size
        ssha = _sha256(spath)
        shard_meta.append({"name": sname, "bytes": sbytes, "sha256": ssha, "files": len(chunk)})
        upload_one(spath, remote_dir)
        print(f"    shard {idx + 1}/{n_shards} for {cache_dir.name} is on Drive", flush=True)

    shutil.rmtree(tmp_stage, ignore_errors=True)

    # Verify remote shard total bytes & count
    size_out = _rclone("size", f"{remote_dir}/shards", "--json").stdout
    remote_info = json.loads(size_out)
    expected_tar_bytes = sum(m["bytes"] for m in shard_meta)
    if int(remote_info["count"]) != n_shards or int(remote_info["bytes"]) != expected_tar_bytes:
        raise RuntimeError(
            f"Drive verification failed for {cache_dir.name}: remote={remote_info} "
            f"expected count={n_shards} bytes={expected_tar_bytes}"
        )

    meta = {
        "cache": cache_dir.name,
        "raw_files": total_files,
        "raw_bytes": total_bytes,
        "n_shards": n_shards,
        "tar_bytes": expected_tar_bytes,
        "shards": shard_meta,
    }
    meta_file = Path(f"/tmp/{cache_dir.name}_meta.json")
    ready_file = Path("/tmp/READY")
    meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    ready_file.write_text("ok\n", encoding="utf-8")
    _rclone("copy", str(meta_file), f"{remote_dir}/")
    _rclone("copy", str(ready_file), f"{remote_dir}/")
    meta_file.unlink(missing_ok=True)
    ready_file.unlink(missing_ok=True)
    print(
        f"  VERIFIED {cache_dir.name} on Drive: raw_files={total_files} raw_bytes={total_bytes:,} "
        f"shards={n_shards} tar_bytes={expected_tar_bytes:,}",
        flush=True,
    )
    return meta


def restore_sharded_cache(cache_dir: Path, remote_dir: str) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_stage = Path("/tmp/restore_shards")
    shutil.rmtree(tmp_stage, ignore_errors=True)
    tmp_stage.mkdir(parents=True, exist_ok=True)
    _rclone(
        "copy",
        f"{remote_dir}/shards",
        str(tmp_stage),
        "--transfers",
        "2",
        "--drive-chunk-size",
        "128M",
        "--retries",
        "15",
        "--retries-sleep",
        "45s",
        "--low-level-retries",
        "3",
        "--tpslimit",
        "2",
    )
    for sp in sorted(tmp_stage.glob("shard_*.tar")):
        with tarfile.open(sp, "r") as tf:
            try:
                tf.extractall(cache_dir, filter="data")
            except TypeError:
                tf.extractall(cache_dir)
        sp.unlink(missing_ok=True)
    shutil.rmtree(tmp_stage, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="restore completed Drive caches if present")
    parser.add_argument("--workers", type=int, default=max(2, os.cpu_count() or 4))
    args = parser.parse_args()

    from lungscope.config import get_config
    from lungscope.settings import get_settings

    settings = get_settings()
    config = get_config()
    data_dir = settings.data_dir
    repo_root = settings.repo_root

    step1_unpack_and_rewrite_manifests(data_dir, repo_root)

    nod_dir = config.cache_dir("nodule")
    det_dir = config.cache_dir("detector")
    have_nod_remote = args.resume and _remote_exists("gdrive:lungscope/caches/nodules/READY")
    have_det_remote = args.resume and _remote_exists("gdrive:lungscope/caches/detector/READY")

    # A detector resume must not download the shards already on Drive. Shard numbers
    # come from the canonical 1,714-name list, not from whatever subset is local.
    if args.resume and have_nod_remote:
        print("== [Stage C resume] nodules READY; finishing missing detector shards only ==", flush=True)
        print("== [Stage C 5/6] Skipping Gate 06 on --resume ==", flush=True)
        if not have_det_remote:
            finish_missing_detector_shards(data_dir, det_dir, args.workers)
        else:
            print("  detector READY is already on Drive", flush=True)
        print("STAGE_C_ARCHIVE_OK=yes", flush=True)
        return 0

    step2_fetch_aux_and_tiny_set(data_dir, repo_root)
    step3_download_train_val_lidc(data_dir, det_dir=det_dir, nodules_complete=have_nod_remote)
    step4_build_caches(data_dir, workers=args.workers)

    nod_files, nod_bytes = _dir_stats(nod_dir)
    det_files, det_bytes = _dir_stats(det_dir)
    print(f"CACHE_RECEIPT nodules files={nod_files} bytes={nod_bytes}", flush=True)
    print(f"CACHE_RECEIPT detector files={det_files} bytes={det_bytes}", flush=True)

    # A resume already has a Gate 06 result for this cache. Re-running the 22-minute
    # pytest does not change the shards and was the expensive part of a rate-limit restart.
    gate_rc = 0
    if not args.resume:
        print("== [Stage C 5/6] Running Step 06 Gate (local + remote) on Colab ==", flush=True)
        gate_proc = subprocess.run(
            ["bash", str(repo_root / "scripts" / "colab_gate.sh"), "06"],
            cwd=str(repo_root),
            text=True,
            capture_output=True,
        )
        gate_out = (gate_proc.stdout or "") + ("\n" + gate_proc.stderr if gate_proc.stderr else "")
        print(gate_out, flush=True)
        Path("/tmp/gate06.log").write_text(gate_out, encoding="utf-8")
        _rclone("copy", "/tmp/gate06.log", "gdrive:lungscope/logs/", check=False)
        gate_rc = gate_proc.returncode
    else:
        print("== [Stage C 5/6] Skipping Gate 06 on --resume ==", flush=True)

    print("== [Stage C 6/6] Reclaiming raw DICOM space & archiving verified caches to Drive ==", flush=True)
    shutil.rmtree(data_dir / "raw" / "lidc_idri", ignore_errors=True)
    if not have_nod_remote:
        _archive_sharded(nod_dir, "gdrive:lungscope/caches/nodules", files_per_shard=200)
    if not have_det_remote:
        # One shard at a time. A shared-client 403 waits 60s and retries that shard only.
        _archive_sharded(det_dir, "gdrive:lungscope/caches/detector", files_per_shard=40)

    if gate_rc != 0:
        print(f"ERROR: Step 06 gate exited with code {gate_rc}", flush=True)
        return gate_rc

    if args.resume:
        print("STAGE_C_ARCHIVE_OK=yes", flush=True)
    else:
        print("STAGE_C_AND_GATE06_OK=yes", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
