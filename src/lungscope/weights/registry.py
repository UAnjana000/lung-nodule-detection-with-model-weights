"""Load a published model from ``model_weights/MANIFEST.json`` alone.

The manifest carries the builder name, its arguments and the preprocessing. This
module does not read ``configs/``, ``data/`` or ``runs/``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

_BUILDERS = {
    "detector": "lungscope.models.detector.build_detector",
    "segmenter": "lungscope.models.segmenter.build_segmenter",
    "classifier": "lungscope.models.classifier.build_classifier",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _call_builder(name: str, arch_args: dict):
    module_name, func_name = _BUILDERS[name].rsplit(".", 1)
    module = __import__(module_name, fromlist=[func_name])
    return getattr(module, func_name)(arch_args)


def load_weights(model_name: str, version: str = "active"):
    """Return ``(model, preprocessing)`` for one published version.

    ``version="active"`` follows the manifest. The file's sha256 is checked before
    the state dict is loaded.
    """
    from lungscope.settings import get_settings

    weights = get_settings().weights_dir
    manifest_path = weights / "MANIFEST.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"{manifest_path} is missing")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    try:
        block = manifest[model_name]
    except KeyError as exc:
        raise KeyError(f"MANIFEST.json has no {model_name!r}") from exc
    chosen = block["active"] if version == "active" else version
    try:
        entry = block["versions"][chosen]
    except KeyError as exc:
        raise KeyError(f"{model_name} has no version {chosen!r}") from exc

    pt_path = (weights / entry["file"]).resolve()
    if not pt_path.is_relative_to(weights.resolve()):
        raise ValueError("weight file must be inside the model registry")
    if "bytes" in entry and pt_path.stat().st_size != int(entry["bytes"]):
        raise ValueError(f"size mismatch for {pt_path.name}")
    digest = _sha256(pt_path)
    if digest != entry["sha256"]:
        raise ValueError(f"sha256 mismatch for {pt_path.name}")

    architecture = entry["architecture"]
    if architecture["builder"] != _BUILDERS[model_name]:
        raise ValueError(f"unexpected architecture builder for {model_name}")
    model = _call_builder(str(architecture["builder"]), dict(architecture.get("arch_args") or {}))
    blob = torch.load(pt_path, map_location="cpu", weights_only=True)
    state = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    _load_state(model, state)
    model.eval()
    return model, dict(entry["preprocessing"])


def _load_state(model, state: dict) -> None:
    """Load a state dict into ``model`` or, for the detector, into ``model.network``.

    Checkpoints saved from training hold the RetinaNet weights without a ``network.``
    prefix. The detector wrapper's own keys start with that prefix.
    """
    own = model.state_dict()
    if set(state).issubset(own):
        model.load_state_dict(state)
        return
    network = getattr(model, "network", None)
    if network is not None and set(state).issubset(network.state_dict()):
        network.load_state_dict(state)
        return
    model.load_state_dict(state)
