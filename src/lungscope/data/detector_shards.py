"""Shard index for the detector cache.

The Drive archive is 43 tarballs, about 60.63 GB. A series is one ``.nii.gz`` and one
``.boxes.json``. ``_archive_sharded`` sorts those filenames and cuts every 40 files, so
the shard of a file is ``file_index // 40`` and can be known without downloading the
archive. This module writes that map and extracts only the members a caller names.
"""

from __future__ import annotations

import hashlib
import json
import tarfile
from pathlib import Path

FILES_PER_SHARD = 40
REMOTE_SHARDS = "gdrive:lungscope/caches/detector/shards"
N_SERIES = 857
N_FILES = 1714


def _slot(name: str) -> tuple[str, str]:
    if name.endswith(".boxes.json"):
        return name[: -len(".boxes.json")], "annotation"
    if name.endswith(".nii.gz"):
        return name[: -len(".nii.gz")], "image"
    raise ValueError(f"detector cache name is not a NIfTI or a boxes json: {name}")


def manifest_from_filenames(
    names: list[str],
    *,
    files_per_shard: int = FILES_PER_SHARD,
    remote: str = REMOTE_SHARDS,
) -> dict:
    """Map each series UID to its image, its annotation, and the archive that holds each."""
    if files_per_shard < 1:
        raise ValueError("files_per_shard must be positive")
    series: dict[str, dict] = {}
    for index, name in enumerate(names):
        uid, slot = _slot(name)
        shard = index // files_per_shard
        entry = series.setdefault(uid, {"series_uid": uid})
        if slot in entry:
            raise ValueError(f"duplicate {slot} for {uid}")
        entry[slot] = {
            "member": name,
            "file_index": index,
            "shard": shard,
            "archive": f"{remote}/shard_{shard:03d}.tar",
            "archive_name": f"shard_{shard:03d}.tar",
        }
    incomplete = sorted(uid for uid, entry in series.items() if "image" not in entry or "annotation" not in entry)
    if incomplete:
        raise ValueError(f"image/annotation pair missing for {incomplete[:5]}")
    return {
        "files_per_shard": files_per_shard,
        "n_series": len(series),
        "n_files": len(names),
        "remote": remote,
        "series": series,
    }


def archives_for_series(manifest: dict, series_uids: list[str]) -> list[dict]:
    """The distinct archives, and the members inside them, needed for these series."""
    grouped: dict[str, dict] = {}
    for uid in series_uids:
        entry = manifest["series"].get(uid)
        if entry is None:
            raise KeyError(f"series {uid} is not in the detector shard manifest")
        for slot in ("annotation", "image"):
            info = entry[slot]
            bucket = grouped.setdefault(
                info["archive_name"],
                {"archive_name": info["archive_name"], "archive": info["archive"], "shard": info["shard"], "members": []},
            )
            bucket["members"].append(info["member"])
    return [grouped[name] for name in sorted(grouped)]


def sha256_file(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def extract_members(
    tar_path: Path,
    dest_dir: Path,
    members: list[str],
    *,
    expected_sha256: str | None = None,
) -> dict:
    """Extract named tar members. A file already present with the member's size is left in place.

    When ``expected_sha256`` is set, the tar is hashed before anything is written. A mismatch
    raises and does not extract. The original archive is not modified.
    """
    tar_path = Path(tar_path)
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    if expected_sha256 is not None:
        actual = sha256_file(tar_path)
        if actual != expected_sha256:
            raise RuntimeError(f"sha256 mismatch for {tar_path.name}: {actual} != {expected_sha256}")
    extracted = []
    skipped = []
    with tarfile.open(tar_path, "r") as handle:
        available = {member.name: member for member in handle.getmembers()}
        missing = [name for name in members if name not in available]
        if missing:
            raise FileNotFoundError(f"{tar_path.name} does not contain {missing}")
        for name in members:
            member = available[name]
            target = dest_dir / Path(name).name
            if target.is_file() and target.stat().st_size == member.size:
                skipped.append(name)
                continue
            source = handle.extractfile(member)
            if source is None:
                raise FileNotFoundError(name)
            target.write_bytes(source.read())
            if target.stat().st_size != member.size:
                raise RuntimeError(f"extracted {name} is {target.stat().st_size} bytes, tar says {member.size}")
            extracted.append(name)
    return {"extracted": extracted, "skipped": skipped, "dest": str(dest_dir)}


def staged_members_ok(dest_dir: Path, members: list[str]) -> bool:
    """True when every named member is already on disk and each boxes file parses.

    A NIfTI is accepted on size alone here. Callers that need the affine load the header.
    """
    dest_dir = Path(dest_dir)
    for name in members:
        path = dest_dir / Path(name).name
        if not path.is_file() or path.stat().st_size <= 0:
            return False
        if name.endswith(".boxes.json"):
            uid = Path(name).name[: -len(".boxes.json")]
            try:
                annotation_is_complete(path, uid)
            except (OSError, ValueError, json.JSONDecodeError):
                return False
    return True


def annotation_is_complete(path: Path, series_uid: str) -> dict:
    """The boxes file parses, names this series, and every box is ``cccwhd`` with 6 numbers."""
    meta = json.loads(Path(path).read_text(encoding="utf-8"))
    if str(meta.get("series_uid")) != str(series_uid):
        raise ValueError(f"{path.name} series_uid is {meta.get('series_uid')!r}, expected {series_uid}")
    if meta.get("box_mode") not in (None, "cccwhd"):
        raise ValueError(f"{path.name} box_mode is {meta.get('box_mode')!r}, expected cccwhd")
    boxes = meta.get("boxes")
    if not isinstance(boxes, list):
        raise ValueError(f"{path.name} has no boxes list")
    for box in boxes:
        values = box.get("box")
        if not isinstance(values, (list, tuple)) or len(values) != 6:
            raise ValueError(f"{path.name} box is not cccwhd length 6: {values!r}")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in values):
            raise ValueError(f"{path.name} box contains a non-numeric value")
    return meta


def write_manifest(path: Path, manifest: dict) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    stored = dict(manifest)
    stored["series"] = {uid: manifest["series"][uid] for uid in sorted(manifest["series"])}
    target.write_text(json.dumps(stored, indent=2) + "\n", encoding="utf-8")
    return target
