"""Step 09 on one Colab L4.

Restores the detector cache one shard at a time (download, extract, delete the tar),
fetches the MONAI bundle from its public URL, then runs the 2-scan overfit. The 60 GB
detector volumes are never all stored as tarballs at once. The nodule and augmented
caches are not restored.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tarfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from colab_stage_c import _dir_stats, step1_unpack_and_rewrite_manifests  # noqa: E402
from colab_step08 import _download_one, _list_remote_shards  # noqa: E402


def restore_detector_sequential(
    det_dir: Path,
    *,
    only_shards: list[int] | None = None,
    members_by_shard: dict[int, list[str]] | None = None,
) -> int:
    """One shard at a time. The tar is deleted before the next download.

    ``only_shards`` limits the download to those archive indexes. Drive objects are
    read and never deleted. A member that is already staged with a parseable boxes
    file is not downloaded again.
    """
    from lungscope.data.detector_shards import extract_members, staged_members_ok

    remote = "gdrive:lungscope/caches/detector"
    existing = _list_remote_shards(remote, "detector")
    names = sorted(existing)
    if len(names) < 43:
        raise RuntimeError(f"detector listing has {len(names)} shards; Drive should have 43")
    if only_shards is not None:
        wanted = {f"shard_{index:03d}.tar" for index in only_shards}
        names = [name for name in names if name in wanted]
        if len(names) != len(wanted):
            raise RuntimeError(f"detector listing is missing {sorted(wanted - set(names))}")
    det_dir.mkdir(parents=True, exist_ok=True)
    stage = Path("/tmp/restore_detector")
    stage.mkdir(parents=True, exist_ok=True)
    print(
        f"  detector: {len(names)} shards, {sum(existing[name] for name in names):,} B, one tar at a time",
        flush=True,
    )
    time.sleep(60)
    for index, name in enumerate(names, start=1):
        shard_index = int(name.removeprefix("shard_").removesuffix(".tar"))
        members = None if members_by_shard is None else members_by_shard.get(shard_index)
        if members and staged_members_ok(det_dir, members):
            print(f"  detector {index}/{len(names)} {name} already staged", flush=True)
            continue
        dest = stage / name
        if dest.is_file() and dest.stat().st_size == existing[name]:
            print(f"  detector {index}/{len(names)} {name} tar already downloaded", flush=True)
        else:
            print(f"  detector {index}/{len(names)} {name} ({existing[name]:,} B)", flush=True)
            _download_one(f"{remote}/shards/{name}", dest)
        if members:
            extract_members(dest, det_dir, members)
        else:
            with tarfile.open(dest, "r") as handle:
                try:
                    handle.extractall(det_dir, filter="data")
                except TypeError:
                    handle.extractall(det_dir)
        dest.unlink(missing_ok=True)
    files, nbytes = _dir_stats(det_dir)
    print(f"  restored detector cache: {files} files, {nbytes:,} B", flush=True)
    return len(names)


def main(argv: list[str] | None = None) -> int:
    import argparse

    import torch
    from lungscope.config import get_config
    from lungscope.settings import get_settings
    from lungscope.train.detector import load_yaml, overfit_two_scans

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="restore all 43 detector shards")
    parser.add_argument("--shards", default="", help="comma-separated shard indexes, for example 0")
    parser.add_argument("--overfit", action="store_true", help="run the overfit after the restore")
    parser.add_argument("--benchmark", action="store_true", help="time load, train steps, and one val forward, then stop")
    parser.add_argument("--benchmark-steps", type=int, default=4)
    parser.add_argument(
        "--steps",
        type=int,
        default=0,
        help="overfit steps; 0 uses benchmark_steps. A shorter run is a smoke test and cannot pass the 20 percent rule",
    )
    args = parser.parse_args(argv)
    only_shards = [int(part) for part in args.shards.split(",") if part.strip()]
    if not args.full and not only_shards:
        print(
            "STEP09_RESTORE_REFUSED a bare run does not download the 43 shards. "
            "Pass --shards 0 for the two-scan archive or --full after the earlier gates pass.",
            flush=True,
        )
        return 2

    print(
        f"STEP09_GPU cuda={torch.cuda.is_available()} "
        f"name={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}",
        flush=True,
    )
    settings = get_settings()
    config = get_config()
    step1_unpack_and_rewrite_manifests(settings.data_dir, settings.repo_root)

    print("== [Step 09 1/3] Restoring detector cache, one shard at a time ==", flush=True)
    det_dir = config.cache_dir("detector")
    restore_detector_sequential(det_dir, only_shards=None if args.full else only_shards)
    if args.benchmark:
        print("== [Step 09 bench] one shard, separated timings ==", flush=True)
        subprocess.run(
            [sys.executable, str(settings.repo_root / "scripts" / "download_bundle.py")],
            cwd=str(settings.repo_root),
            check=False,
        )
        weights = settings.bundles_dir / "lung_nodule_ct_detection" / "models" / "model.pt"
        from lungscope.train.detector import benchmark_cached_subset

        result = benchmark_cached_subset(
            det_dir,
            load_yaml(settings.repo_root / "configs" / "detector.yaml"),
            n_steps=int(args.benchmark_steps),
            weights_path=weights if weights.is_file() else None,
        )
        print("STEP09_BENCH " + json.dumps(result), flush=True)
        out = Path("/tmp/step09_bench.json")
        out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        from colab_stage_c import _rclone

        _rclone("copy", str(out), "gdrive:lungscope/runs/detector/", check=False)
        return 0
    if not args.overfit:
        print("STEP09_OVERFIT_SKIPPED restore finished; overfit was not requested", flush=True)
        return 0

    print("== [Step 09 2/3] Fetching the public MONAI bundle ==", flush=True)
    bundle = subprocess.run(
        [sys.executable, str(settings.repo_root / "scripts" / "download_bundle.py")],
        cwd=str(settings.repo_root),
        text=True,
    )
    if bundle.returncode != 0:
        print(f"STEP09_BUNDLE_RC={bundle.returncode}", flush=True)
        return bundle.returncode

    print("== [Step 09 3/3] 2-scan overfit ==", flush=True)
    cfg = load_yaml(settings.repo_root / "configs" / "detector.yaml")
    benchmark = int(cfg.get("benchmark_steps", 40))
    steps = int(args.steps) if args.steps else benchmark
    weights = None
    if args.from_bundle:
        weights = settings.bundles_dir / "lung_nodule_ct_detection" / "models" / "model.pt"
        if not weights.is_file():
            print(f"STEP09_WEIGHTS_MISSING {weights}", flush=True)
            return 1
    checkpoint = Path("/tmp/step09_finetune.pt")
    started = time.time()
    result = overfit_two_scans(
        cfg,
        det_dir,
        steps=steps,
        weights_path=weights,
        checkpoint_path=checkpoint,
    )
    result["seconds"] = round(time.time() - started, 1)
    result["benchmark_steps"] = benchmark
    print("STEP09_OVERFIT " + json.dumps(result), flush=True)
    out = Path("/tmp/step09_overfit.json")
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    from colab_stage_c import _rclone

    _rclone("copy", str(out), "gdrive:lungscope/runs/detector/", check=False)
    if checkpoint.is_file():
        _rclone("copy", str(checkpoint), "gdrive:lungscope/runs/detector/", check=False)
    if args.from_bundle:
        print(
            f"STEP09_FINETUNE_RC=0 steps={steps} last={result['last']} ratio={result['ratio']}",
            flush=True,
        )
        return 0
    if steps < benchmark:
        print(
            f"STEP09_SMOKE_RC=0 steps={steps} scale={result['scale']} "
            "this is not the 40-step overfit gate",
            flush=True,
        )
        return 0
    if not result["passed"]:
        print("STEP09_OVERFIT_RC=1", flush=True)
        return 1
    print("STEP09_OVERFIT_RC=0", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
