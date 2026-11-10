"""Download the MONAI detector bundle and the LUNA16 split files (step 03).

Neither source lists a stable directory listing, so the files are named explicitly here. The
URLs and the SHA/MD5 expectations come from the bundle's own metadata, read from the upstream
repository while the task was done:

* `configs/*.json` and the model card live in `Project-MONAI/model-zoo`.
* the weight file URL is declared in the bundle's `large_files.yml`, which is the bundle's
  own claim about where its weight lives (md5 recorded there as well).
* the LUNA16 ten-fold split archive is the one the bundle's README links to.

`STEPS.md` step 03 also wants `data/manifests/bundle_train_series.txt`: the series the bundle
trained on. That is derived from the split JSONs after download, so this script writes it.

    `python scripts/download_bundle.py`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from lungscope.settings import get_settings

UA = {"User-Agent": "lungscope/0.1 (+step03 bundle)"}
CHUNK = 4 * 1024 * 1024

RAW = "https://raw.githubusercontent.com/Project-MONAI/model-zoo/dev/models/lung_nodule_ct_detection"
WEIGHT_URL = (
    "https://developer.download.nvidia.com/assets/Clara/monai/tutorials/model_zoo/"
    "model_lung_nodule_ct_detection.pt"
)
WEIGHT_MD5 = "b2e732a7c2786e2f8398fa45293b1e73"
SPLIT_URL = (
    "https://github.com/Project-MONAI/MONAI-extra-test-data/releases/download/0.8.1/"
    "LUNA16_datasplit-20220615T233840Z-001.zip"
)

CONFIGS = (
    "configs/metadata.json",
    "configs/inference.json",
    "configs/train.json",
    "configs/evaluate.json",
    "configs/inference_trt.json",
    "configs/logging.conf",
    "docs/README.md",
    "docs/data_license.txt",
    "LICENSE",
    "large_files.yml",
)


def fetch(url: str, target: Path, expected_md5: str | None = None, log=print) -> Path:
    """Download one file, verifying an MD5 when the source publishes one."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size:
        if expected_md5 is None or _md5(target) == expected_md5:
            log(f"  exists: {target.name}")
            return target
        log(f"  checksum mismatch, refetching: {target.name}")

    request = urllib.request.Request(url, headers=UA)
    try:
        with urllib.request.urlopen(request, timeout=120) as response:  # noqa: S310
            data = response.read()
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"{url}: HTTP {exc.code}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"{url}: {exc.reason}") from exc

    target.write_bytes(data)
    if expected_md5:
        actual = _md5(target)
        if actual != expected_md5:
            target.unlink()
            raise RuntimeError(f"{target.name}: md5 {actual} != {expected_md5}")
    log(f"  fetched: {target.name} ({len(data) / 1024:.0f} kB)")
    return target


def _md5(path: Path) -> str:
    digest = hashlib.md5()  # noqa: S324 - integrity against the publisher's value only
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def unpack(archive: Path, destination: Path, log=print) -> int:
    """Extract a zip, refusing paths that escape the destination.

    "Already extracted" is decided by looking for files other than the archive itself: the
    archive is often stored in the very folder it extracts into, so an ``any(iterdir())``
    test would wrongly conclude the work was finished.
    """
    destination.mkdir(parents=True, exist_ok=True)
    present = [p for p in destination.iterdir() if p != archive and not p.name.startswith(".")]
    if present:
        log(f"  already extracted: {destination} ({len(present)} entries)")
        return 0
    written = 0
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = info.filename
            if name.startswith("/") or ".." in Path(name).parts:
                raise RuntimeError(f"unsafe path in {archive.name}: {name}")
            out = destination / name
            out.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, out.open("wb") as dst:
                dst.write(src.read())
            written += 1
    log(f"  extracted {written} files into {destination}")
    return written


def _image_of(entry) -> str:
    """The series identifier of one split entry.

    The split files store objects such as ``{"image": "...", "box": [...]}``, not bare
    strings; both shapes are accepted so the reader survives either form.
    """
    if isinstance(entry, str):
        return entry
    if isinstance(entry, dict):
        for key in ("image", "seriesuid", "series_uid", "name"):
            value = entry.get(key)
            if isinstance(value, str) and value:
                return value
    return ""


def write_train_series(split_dir: Path, destination: Path) -> tuple[int, dict]:
    """Write the series the bundle's detector trains on, and report the measured counts.

    The bundle's own configs point at ``LUNA16_datasplit/dataset_fold0.json`` and load
    ``training`` for training and ``validation`` for inference, so "the series the pretrained
    model trained on" is exactly fold 0's ``training`` list. Measured from the shipped files
    (``scripts/probe_split_entry.py``):

    * fold 0 training: 534 series
    * fold 0 validation (= `subset0`, the held-out fold): 67 annotated series
    * unique annotated series across all folds: 601
    * `candidates.csv`, which covers every LUNA16 scan, names 888

    `STEPS.md` expects "about 900" training series. The downloaded bundle does not contain a
    list that large: its ten-fold files partition the same 601 annotated series, so 534 is the
    largest honest value for fold 0. The difference is recorded in `MODEL.md` rather than
    papered over.

    Only the ``mhd_original`` variant is read, because the other two list the same scans in
    DICOM and NIfTI naming and merging them would triple the count.
    """
    variants = sorted(
        d for d in split_dir.rglob("*_original") if d.is_dir() and d.name.startswith("mhd")
    )
    search_root = variants[0] if variants else split_dir

    fold0_path = search_root / "dataset_fold0.json"
    if not fold0_path.is_file():
        raise RuntimeError(f"missing {fold0_path}")

    payload = json.loads(fold0_path.read_text(encoding="utf-8"))
    train = [uid for uid in (_image_of(e) for e in payload.get("training", [])) if uid]
    held_out = [uid for uid in (_image_of(e) for e in payload.get("validation", [])) if uid]

    def stem(value: str) -> str:
        return Path(value).name.rsplit(".", 1)[0]

    train_stems = {stem(uid) for uid in train}
    held_stems = {stem(uid) for uid in held_out}

    # The gate's real invariant: nothing the detector trained on may sit in the held-out fold.
    leaked = train_stems & held_stems
    if leaked:
        raise RuntimeError(f"{len(leaked)} training series are also in fold 0 validation")

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(sorted(train_stems)) + "\n", encoding="utf-8")
    stats = {
        "fold0_training": len(train_stems),
        "fold0_validation": len(held_stems),
        "overlap": 0,
    }
    return len(train_stems), stats


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=settings.bundles_dir / "lung_nodule_ct_detection")
    parser.add_argument("--splits", type=Path, default=settings.data_dir / "raw" / "luna16" / "splits")
    parser.add_argument("--train-series", type=Path,
                        default=settings.manifests_dir / "bundle_train_series.txt")
    parser.add_argument("--skip-weight", action="store_true", help="configs and splits only")
    args = parser.parse_args(argv)

    bundle = args.root
    print(f"bundle: {bundle}")
    bundle.mkdir(parents=True, exist_ok=True)
    (bundle / "models").mkdir(parents=True, exist_ok=True)

    mistakes: list[str] = []
    for relative in CONFIGS:
        try:
            fetch(f"{RAW}/{relative}", bundle / relative)
        except RuntimeError as exc:
            mistakes.append(str(exc))
            print(f"  FAILED {relative}: {exc}")

    if not args.skip_weight:
        print(f"weight: {WEIGHT_URL}")
        try:
            fetch(WEIGHT_URL, bundle / "models" / "model.pt", WEIGHT_MD5)
        except RuntimeError as exc:
            mistakes.append(str(exc))
            print(f"  FAILED weight: {exc}")

    print(f"splits: {SPLIT_URL}")
    archive = args.splits / "LUNA16_datasplit.zip"
    try:
        fetch(SPLIT_URL, archive)
        unpack(archive, args.splits)
    except RuntimeError as exc:
        mistakes.append(str(exc))
        print(f"  FAILED splits: {exc}")

    try:
        written, stats = write_train_series(args.splits, args.train_series)
        print(f"train series written: {written} -> {args.train_series}")
        print(f"  fold 0 training  : {stats['fold0_training']}")
        print(f"  fold 0 validation: {stats['fold0_validation']} (this is `subset0`)")
        print(f"  overlap          : {stats['overlap']} (must be 0)")
    except (RuntimeError, OSError) as exc:
        mistakes.append(str(exc))
        print(f"  FAILED train series: {exc}")

    if mistakes:
        print(json.dumps({"failed": mistakes}, indent=2))
        return 1
    print("bundle complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
