"""Stage D Step 08 on Google Colab CPU: restore nodule cache + LIDC XMLs, generate offline augmented set, archive to Drive, and run Gate 08.

Obeys STEPS.md Step 08:
1. Unpacks manifests, nodules.parquet, and original LIDC XML archive (`raw/lidc_idri_xml`).
2. Restores `processed/nodules` (`2,388` `.npz` cubes) from `gdrive:lungscope/caches/nodules`.
3. Runs 20-nodule verification pass first (`generate_augmented_set("mix", limit=20)`), then
   generates the full `mix` training set (`1,976` nodules x `k=4` = `7,904` samples) across
   CPU workers (or restores from Drive when `--resume` finds `READY`).
4. Archives `augmented/mix` as sharded `.tar` files to `gdrive:lungscope/caches/augmented_mix`.
5. Runs `scripts/colab_gate.sh 08` (`tests/step08/local` + `tests/step08/remote`, including
   MONAI online transforms and 20 original LIDC XMLs vs `pylidc.sqlite`).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from colab_stage_c import (  # noqa: E402
    TCIA_XML_URL,
    _dir_stats,
    _rclone,
    _remote_exists,
    _remote_shard_sizes,
    step1_unpack_and_rewrite_manifests,
    upload_one,
)


def _ensure_lidc_xml(data_dir: Path) -> None:
    import urllib.request

    xml_dir = data_dir / "raw" / "lidc_idri_xml"
    if _dir_stats(xml_dir)[0] >= 100:
        return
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


def _download_one(remote_path: str, dest: Path) -> None:
    """Copy one remote shard down, waiting out a shared-client 403."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, 31):
        proc = _rclone(
            "copyto",
            remote_path,
            str(dest),
            "--drive-chunk-size",
            "128M",
            "--retries",
            "1",
            "--low-level-retries",
            "1",
            "--tpslimit",
            "2",
            check=False,
        )
        if proc.returncode == 0 and dest.is_file() and dest.stat().st_size > 1024:
            return
        detail = (proc.stderr or proc.stdout or "").strip().splitlines()
        line = detail[-1][:240] if detail else f"exit {proc.returncode}"
        rate_limited = "403" in (proc.stderr or "") or "rateLimit" in (proc.stderr or "")
        wait = 60 if rate_limited else min(180, 20 * attempt)
        print(f"    download {dest.name} attempt {attempt}/30 failed; sleeping {wait}s; {line}", flush=True)
        time.sleep(wait)
    raise RuntimeError(f"gave up downloading {remote_path} after 30 attempts")


def _list_remote_shards(remote_dir: str, label: str) -> dict[str, int]:
    """``shard_*.tar`` sizes. A 403 waits 60s, up to 30 tries."""
    for attempt in range(1, 31):
        listed = _rclone(
            "lsf",
            f"{remote_dir}/shards",
            "--format",
            "ps",
            "--separator",
            ";",
            check=False,
        )
        if listed.returncode == 0:
            existing: dict[str, int] = {}
            for line in listed.stdout.splitlines():
                if ";" not in line:
                    continue
                name, size_text = line.strip().split(";", 1)
                if name.startswith("shard_") and size_text.isdigit() and int(size_text) > 1024:
                    existing[name] = int(size_text)
            return existing
        detail = (listed.stderr or listed.stdout or "").strip().splitlines()
        line = detail[-1][:240] if detail else f"exit {listed.returncode}"
        print(f"  listing {label} shards attempt {attempt}/30 failed; sleeping 60s; {line}", flush=True)
        time.sleep(60)
    raise RuntimeError(f"gave up listing {remote_dir}/shards after 30 attempts")


def _restore_shard_dir(dest_dir: Path, remote_dir: str, label: str) -> int:
    """Download every shard in one ``rclone copy --transfers 1``, then extract.

    A new ``rclone`` process looks up the Drive root again, and that lookup is what
    403s after the first shard. One process with ``--transfers 1`` still moves a
    single file at a time, and a retry continues from the files already on disk.
    This never reads the detector cache.
    """
    existing = _list_remote_shards(remote_dir, label)
    names = sorted(existing)
    if not names:
        print(f"  no {label} shards on Drive", flush=True)
        return 0
    print(f"  {label}: {len(names)} shards, {sum(existing.values()):,} B", flush=True)
    dest_dir.mkdir(parents=True, exist_ok=True)
    tmp_stage = Path(f"/tmp/restore_{label}")
    tmp_stage.mkdir(parents=True, exist_ok=True)
    # Let the listing's Drive call age out of the shared per-minute window.
    time.sleep(60)

    for attempt in range(1, 31):
        print(f"  copying {label} shards, one file at a time (attempt {attempt}/30)", flush=True)
        proc = _rclone(
            "copy",
            f"{remote_dir}/shards",
            str(tmp_stage),
            "--transfers",
            "1",
            "--include",
            "shard_*.tar",
            "--drive-chunk-size",
            "128M",
            "--retries",
            "1",
            "--low-level-retries",
            "1",
            "--tpslimit",
            "2",
            "--stats",
            "30s",
            "--stats-one-line",
            check=False,
        )
        ready = [
            name
            for name in names
            if (tmp_stage / name).is_file() and (tmp_stage / name).stat().st_size == existing[name]
        ]
        print(f"    {len(ready)}/{len(names)} {label} shards on disk", flush=True)
        if proc.returncode == 0 and len(ready) == len(names):
            break
        detail = (proc.stderr or proc.stdout or "").strip().splitlines()
        line = detail[-1][:240] if detail else f"exit {proc.returncode}"
        print(f"    {label} copy attempt {attempt}/30 incomplete; sleeping 60s; {line}", flush=True)
        time.sleep(60)
    else:
        raise RuntimeError(f"gave up downloading {remote_dir}/shards after 30 attempts")

    for name in names:
        dest = tmp_stage / name
        print(f"  extracting {label} {name} ({existing[name]:,} B)", flush=True)
        with tarfile.open(dest, "r") as tf:
            try:
                tf.extractall(dest_dir, filter="data")
            except TypeError:
                tf.extractall(dest_dir)
        dest.unlink(missing_ok=True)
    shutil.rmtree(tmp_stage, ignore_errors=True)
    print(f"  restored {len(names)} {label} shards into {dest_dir}", flush=True)
    return len(names)


def _restore_partial_augmented(mix_dir: Path, remote_dir: str) -> int:
    """Put shards already on Drive back into ``augmented/mix`` so generation can skip them."""
    return _restore_shard_dir(mix_dir, remote_dir, "augmented")


def _archive_sample_dirs(recipe_dir: Path, remote_dir: str, dirs_per_shard: int = 500) -> None:
    """Archive sample directories one shard at a time, skipping any shard already on Drive."""
    from colab_stage_c import _sha256

    subdirs = sorted(p for p in recipe_dir.iterdir() if p.is_dir())
    index_path = recipe_dir / "index.parquet"
    if not index_path.is_file():
        raise FileNotFoundError(f"missing {index_path}")

    n_shards = math.ceil(len(subdirs) / dirs_per_shard)
    tmp_stage = Path("/tmp/aug_shards")
    shutil.rmtree(tmp_stage, ignore_errors=True)
    tmp_stage.mkdir(parents=True, exist_ok=True)

    existing_remote = _remote_shard_sizes(remote_dir)
    shard_meta: list[dict] = []

    for idx in range(n_shards):
        chunk = subdirs[idx * dirs_per_shard : (idx + 1) * dirs_per_shard]
        sname = f"shard_{idx:03d}.tar"
        if existing_remote.get(sname, 0) > 1024:
            rbytes = existing_remote[sname]
            shard_meta.append({"name": sname, "bytes": rbytes, "sha256": "remote_verified", "dirs": len(chunk)})
            print(f"    shard {sname} ({rbytes:,} B) already on Drive; skipping", flush=True)
            continue
        spath = tmp_stage / sname
        with tarfile.open(spath, "w") as tf:
            if idx == 0:
                tf.add(index_path, arcname="index.parquet")
            for d in chunk:
                tf.add(d, arcname=d.name)
        sbytes = spath.stat().st_size
        shard_meta.append({"name": sname, "bytes": sbytes, "sha256": _sha256(spath), "dirs": len(chunk)})
        upload_one(spath, remote_dir)
        print(f"    uploaded {idx + 1}/{n_shards} augmented shards", flush=True)

    shutil.rmtree(tmp_stage, ignore_errors=True)

    size_out = _rclone("size", f"{remote_dir}/shards", "--json").stdout
    remote_info = json.loads(size_out)
    expected_bytes = sum(m["bytes"] for m in shard_meta)
    if int(remote_info["count"]) != n_shards or int(remote_info["bytes"]) != expected_bytes:
        raise RuntimeError(f"Drive size mismatch for augmented set: {remote_info} vs {expected_bytes}")

    raw_files, raw_bytes = _dir_stats(recipe_dir)
    meta = {
        "recipe": recipe_dir.name,
        "sample_dirs": len(subdirs),
        "raw_files": raw_files,
        "raw_bytes": raw_bytes,
        "n_shards": n_shards,
        "tar_bytes": expected_bytes,
    }
    Path("/tmp/aug_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    Path("/tmp/READY").write_text("ok\n", encoding="utf-8")
    _rclone("copy", "/tmp/aug_meta.json", f"{remote_dir}/")
    _rclone("copy", "/tmp/READY", f"{remote_dir}/")
    Path("/tmp/aug_meta.json").unlink(missing_ok=True)
    Path("/tmp/READY").unlink(missing_ok=True)
    print(f"AUGMENTED_RECEIPT {json.dumps(meta)}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    import pandas as pd
    from lungscope.augment import get_augment_config
    from lungscope.augment.offline import generate_augmented_set, set_size_bytes
    from lungscope.config import get_config
    from lungscope.settings import get_settings

    settings = get_settings()
    config = get_config()
    aug_cfg = get_augment_config()
    data_dir = settings.data_dir
    repo_root = settings.repo_root

    step1_unpack_and_rewrite_manifests(data_dir, repo_root)
    _ensure_lidc_xml(data_dir)

    print("== [Step 08 1/4] Restoring Step 06 nodule cache from Drive ==", flush=True)
    print("  detector cache is not restored and not rebuilt", flush=True)
    nod_dir = config.cache_dir("nodule")
    n_nod = _restore_shard_dir(nod_dir, "gdrive:lungscope/caches/nodules", "nodules")
    if n_nod < 12:
        raise RuntimeError(f"nodule restore got {n_nod} shards; Drive has 12")
    print(f"  restored nodules cache: {_dir_stats(nod_dir)[0]} files", flush=True)

    mix_dir = aug_cfg.augmented_dir("mix")
    remote_aug = "gdrive:lungscope/caches/augmented_mix"

    if args.resume and _remote_exists(f"{remote_aug}/READY"):
        print("== [Step 08 2/4] Restoring augmented/mix from Drive (--resume, READY) ==", flush=True)
        _restore_partial_augmented(mix_dir, remote_aug)
        # Fix sample_dir / paths in index.parquet if data_dir changed
        idx_path = mix_dir / "index.parquet"
        if idx_path.is_file():
            df = pd.read_parquet(idx_path)
            for col in ("sample_dir", "image_path", "xml_path", "meta_path"):
                if col in df.columns:
                    df[col] = df[col].map(
                        lambda s: str(mix_dir / Path(str(s)).name)
                        if col == "sample_dir"
                        else str(mix_dir / Path(str(s)).parent.name / Path(str(s)).name)
                    )
            df.to_parquet(idx_path, index=False)
    else:
        if args.resume:
            print("== [Step 08 2/4] Restoring partial augmented shards before generation ==", flush=True)
            _restore_partial_augmented(mix_dir, remote_aug)
        print("== [Step 08 2/4] Generating 20-nodule tiny verification set first ==", flush=True)
        generate_augmented_set("mix", limit=20, workers=args.workers)
        print("== [Step 08 2/4] Fail-fast local gate on the 20-nodule set ==", flush=True)
        tiny = subprocess.run(
            [sys.executable, "-m", "pytest", "tests/step08/local", "-q"],
            cwd=str(repo_root),
            text=True,
            capture_output=True,
        )
        tiny_out = (tiny.stdout or "") + ("\n" + tiny.stderr if tiny.stderr else "")
        print(tiny_out, flush=True)
        if tiny.returncode != 0:
            print(f"STEP08_TINY_GATE_RC={tiny.returncode}", flush=True)
            return tiny.returncode
        print("== [Step 08 3/4] Generating full training split augmented set (mix, k=4) ==", flush=True)
        generate_augmented_set("mix", workers=args.workers)
        _archive_sample_dirs(mix_dir, remote_aug, dirs_per_shard=500)

    files_cnt, bytes_cnt = set_size_bytes("mix")
    print(f"STEP08_MIX_SIZE files={files_cnt} bytes={bytes_cnt} gib={bytes_cnt / (1024**3):.3f}", flush=True)

    print("== [Step 08 4/4] Running Step 08 Gate (local + remote) on Colab ==", flush=True)
    gate_proc = subprocess.run(
        ["bash", str(repo_root / "scripts" / "colab_gate.sh"), "08"],
        cwd=str(repo_root),
        text=True,
        capture_output=True,
    )
    gate_out = (gate_proc.stdout or "") + ("\n" + gate_proc.stderr if gate_proc.stderr else "")
    print(gate_out, flush=True)
    Path("/tmp/gate08.log").write_text(gate_out, encoding="utf-8")
    _rclone("copy", "/tmp/gate08.log", "gdrive:lungscope/logs/", check=False)
    if gate_proc.returncode != 0:
        return gate_proc.returncode

    print("STEP08_OK=yes", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
