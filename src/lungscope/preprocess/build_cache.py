"""Command-line front end for the step 06 caches.

    python -m lungscope.preprocess.build_cache nodule --split train
    python -m lungscope.preprocess.build_cache detector --split val
    python -m lungscope.preprocess.build_cache all          # both, both splits
    python -m lungscope.preprocess.build_cache report       # sizes, for MODEL.md

Both builders skip files that already exist, so re-running after an interruption is cheap.
`test` is refused everywhere: `STEPS.md` step 06 caches train and val only.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _dir_size(path: Path) -> tuple[int, int]:
    """``(file count, total bytes)`` for a cache directory."""
    if not path.is_dir():
        return 0, 0
    files = [p for p in path.rglob("*") if p.is_file()]
    return len(files), sum(p.stat().st_size for p in files)


def report() -> int:
    """Print both cache sizes, in the shape `STEPS.md` wants for MODEL.md."""
    from lungscope.config import get_config

    config = get_config()
    for kind, label in (("nodule", "nodule cache"), ("detector", "detector cache")):
        directory = config.cache_dir(kind)
        count, size = _dir_size(directory)
        print(f"{label}: {count:,} files, {size / 1e9:.2f} GB -> {directory}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "what",
        choices=["nodule", "detector", "all", "report"],
        help="which cache to build, or report the sizes",
    )
    parser.add_argument(
        "--split",
        action="append",
        choices=["train", "val"],
        help="repeatable; defaults to every split preprocess.yaml lists",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="worker processes (defaults to automatic multi-core scaling)",
    )
    args = parser.parse_args(argv)

    if args.what == "report":
        return report()

    from lungscope.config import get_config
    from lungscope.preprocess.pipeline import (
        build_both_caches,
        build_cache,
        build_detector_cache,
    )

    splits = tuple(args.split) if args.split else get_config().cache_splits
    for split in splits:
        if args.what == "all":
            print(f"== combined nodule + detector caches: {split} ==")
            build_both_caches(split, workers=args.workers)
        elif args.what == "nodule":
            print(f"== nodule cache: {split} ==")
            build_cache(split, workers=args.workers)
        elif args.what == "detector":
            print(f"== detector cache: {split} ==")
            build_detector_cache(split, workers=args.workers)
    return report()


if __name__ == "__main__":
    sys.exit(main())
