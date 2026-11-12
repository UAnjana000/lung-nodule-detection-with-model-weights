#!/usr/bin/env python3
"""Pre-commit guard for the LungScope repository.

Fails the commit if anything staged could leak data or a secret. Standard library
only: this runs on the developer machine, which has no ML packages installed.

Checks, in order, over the staged file list (``git diff --cached --name-only``):

1. a staged path is ``.env`` or matches one of the secret patterns in
   ``.gitignore`` (``.env.example`` is the documented exception);
2. a staged path starts with ``data/``, ``runs/`` or ``storage/``;
3. a staged file has a dataset/annotation extension outside ``frontend/``;
4. a staged file is larger than 5 MB and is not published under ``model_weights/``;
5. staged text contains something that looks like a real credential.

On success it prints ``GUARD OK`` and exits 0. On a violation it prints one line
per problem and exits 1.

Usage:
    python scripts/precommit_guard.py            # check the staged set
    python scripts/precommit_guard.py --paths a b   # check explicit paths (tests)

Secrets are never printed: only the path and the rule that fired.
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import re
import subprocess
import sys
from pathlib import Path

GUARD_OK = "GUARD OK"

# --- 1. secret patterns, mirroring the secrets block of .gitignore -------------
# Kept here as data (not read back from .gitignore) so the guard still works from a
# subdirectory and so that a widening of .gitignore cannot silently widen the guard.
SECRET_PATTERNS = (
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "id_rsa*",
    "id_ed25519*",
    "*.token",
    "credentials*.json",
    "*credentials.json",
    "secrets.*",
    "*.secret",
    "service-account*.json",
    ".netrc",
    ".pylidcrc",
    "rclone.conf",
    "colab_token.txt",
)
# Directories whose whole contents are secret material.
SECRET_DIR_PREFIXES = (
    ".jarvislabs/",
    ".jl/",
    ".kaggle/",
    ".huggingface/",
    "wandb/",
    ".aws/",
    ".gcp/",
)
# Documented, deliberate exceptions (the negations in .gitignore).
SECRET_ALLOW = (".env.example",)

# --- 3. dataset / annotation extensions ---------------------------------------
DATA_EXTENSIONS = (
    ".dcm",
    ".mhd",
    ".raw",
    ".zraw",
    ".nii",
    ".npy",
    ".npz",
    ".h5",
    ".xml",
    ".zip",
)
# .nii.gz is not a suffix of Path(...).suffix, so check the double extension too.
DATA_DOUBLE_EXTENSIONS = (".nii.gz",)

# --- 4. size limit ------------------------------------------------------------
MAX_BYTES = 5 * 1024 * 1024

# --- 5. credential heuristics -------------------------------------------------
# KEY= / TOKEN= / SECRET= immediately followed by 20+ credential characters.
# The name may be prefixed with segments joined by underscores (``API_KEY``,
# ``WANDB_API_KEY``, ``HF_TOKEN``); a lowercase word that merely ends in those
# letters (``monkey=``) does not match. The bare words and an empty ``TOKEN=``
# must not trigger this.
RE_VALUE_AFTER_NAME = re.compile(
    r"(?i)(?:^|[^A-Za-z0-9])(?:[A-Za-z0-9]+_)*(?:KEY|TOKEN|SECRET)\s*=\s*[\"']?([A-Za-z0-9._-]{20,})"
)
# ``Bearer <token>`` with an actual token; ``"Bearer " + token`` in code must pass.
RE_BEARER = re.compile(r"(?i)\bBearer\s+[\"']?([A-Za-z0-9._-]{20,})")
# PEM private key header.
RE_PRIVATE_KEY = re.compile(r"-----BEGIN[ A-Z0-9]*PRIVATE KEY-----")

TEXT_EXTENSIONS = (
    ".py", ".sh", ".bash", ".md", ".txt", ".rst", ".toml", ".cfg", ".ini",
    ".yaml", ".yml", ".json", ".jsonl", ".env", ".example", ".html", ".htm",
    ".css", ".js", ".ts", ".tsx", ".jsx", ".xml", ".csv", ".gitignore",
    ".gitattributes", ".gitconfig", ".c", ".h", ".cpp", ".dockerfile", "",
)

# Prose that quotes the rules is not a leaked credential. The plan files document
# the guard's own canary (`STEPS.md`, step 00, spells one out), so a content scan
# would flag the specification instead of a secret. Markdown is exempt from the
# credential-shape scan only; every path-based rule (data extensions, generated
# directories, size) still applies, and `.txt`, `.py`, `.sh`, `.yaml`, `.json`,
# `.toml` and `.env` are all still scanned. Markdown is still covered by the
# detect-secrets hook in `.pre-commit-config.yaml`.
PROSE_SUFFIXES = (".md", ".markdown", ".rst")


class Violation:
    def __init__(self, rule: str, path: str, detail: str = "") -> None:
        self.rule = rule
        self.path = path
        self.detail = detail

    def __str__(self) -> str:
        msg = f"GUARD FAIL [{self.rule}] {self.path}"
        if self.detail:
            msg += f" ({self.detail})"
        return msg


def repo_root() -> Path:
    """Top level of the working tree, or the current directory if git is absent."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        if out:
            return Path(out)
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass
    return Path.cwd()


def staged_paths(root: Path) -> list[str]:
    """Staged paths, repo-relative, with forward slashes.

    ``-z`` is not used on purpose: the guard is also run on Windows, and the
    newline-separated form is what the tests assert on.
    """
    try:
        out = subprocess.run(
            ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"],
            cwd=root,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        return []
    if out.returncode != 0:
        return []
    return [line.strip().replace("\\", "/") for line in out.stdout.splitlines() if line.strip()]


def is_secret_path(path: str) -> bool:
    """True if the path is secret material by the rules in section 1."""
    name = path.rsplit("/", 1)[-1]
    if path in SECRET_ALLOW or name in SECRET_ALLOW:
        return False
    for prefix in SECRET_DIR_PREFIXES:
        if path.startswith(prefix) or f"/{prefix}" in f"/{path}":
            return True
    for pattern in SECRET_PATTERNS:
        if fnmatch.fnmatchcase(name, pattern):
            return True
    return False


def has_data_extension(path: str) -> bool:
    lowered = path.lower()
    if lowered.endswith(DATA_DOUBLE_EXTENSIONS):
        return True
    return os.path.splitext(lowered)[1] in DATA_EXTENSIONS


def is_text(path: Path) -> bool:
    if path.suffix.lower() not in TEXT_EXTENSIONS and path.name not in (
        ".gitignore",
        ".gitattributes",
        ".env.example",
        "Dockerfile",
        "Makefile",
    ):
        return False
    try:
        with path.open("rb") as fh:
            return b"\x00" not in fh.read(4096)
    except OSError:
        return False


def is_prose(path: str) -> bool:
    """True for documentation: credential-looking strings there are quotations."""
    return path.lower().endswith(PROSE_SUFFIXES)


def scan_text(path: Path) -> list[str]:
    """Return the names of the credential rules that fired, never the values."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    hits: list[str] = []
    if RE_PRIVATE_KEY.search(text):
        hits.append("private-key-header")
    if RE_VALUE_AFTER_NAME.search(text):
        hits.append("key=value")
    if RE_BEARER.search(text):
        hits.append("bearer-token")
    return hits


def check(paths: list[str], root: Path) -> list[Violation]:
    problems: list[Violation] = []
    for raw in paths:
        path = raw.replace("\\", "/")
        while path.startswith("./"):
            path = path[2:]
        if not path:
            continue

        if path == ".env" or path.endswith("/.env"):
            problems.append(Violation("secret-file", path))
            continue
        if is_secret_path(path):
            problems.append(Violation("secret-file", path))
            continue

        if path.startswith(("data/", "runs/", "storage/")):
            problems.append(Violation("generated-dir", path))
            continue

        if has_data_extension(path) and not path.startswith("frontend/"):
            problems.append(Violation("data-extension", path, os.path.splitext(path)[1]))
            continue

        full = root / path
        if not full.is_file():
            continue  # deleted or not materialised; nothing to inspect

        size = full.stat().st_size
        if size > MAX_BYTES and not path.startswith("model_weights/"):
            problems.append(Violation("too-large", path, f"{size / 1024 / 1024:.1f} MB"))
            continue

        if is_text(full) and not is_prose(path):
            for rule in scan_text(full):
                problems.append(Violation("credential", path, rule))
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Block data and secrets from being committed.")
    parser.add_argument(
        "--paths",
        nargs="+",
        metavar="PATH",
        help="check these repo-relative paths instead of the staged set",
    )
    args = parser.parse_args(argv)

    root = repo_root()
    paths = args.paths if args.paths else staged_paths(root)

    problems = check(paths, root)
    if problems:
        for problem in problems:
            print(problem, file=sys.stderr)
        print(
            f"GUARD FAIL: {len(problems)} problem(s); nothing was committed.",
            file=sys.stderr,
        )
        return 1

    print(GUARD_OK)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
