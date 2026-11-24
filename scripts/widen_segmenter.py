"""Initialize the 16-filter SegResNet from a verified 8-filter checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from lungscope.data.detector_shards import sha256_file
from lungscope.models.segmenter import build_segmenter


def widen_state_dict(original, target, *, noise: float = 0.0, seed: int = 0):
    """Duplicate adjacent hidden channels while keeping eight GroupNorm groups."""
    if original.keys() != target.keys() or not 0 <= noise <= 1:
        raise ValueError("incompatible SegResNet tensors or symmetry-breaking noise")
    rng = torch.Generator().manual_seed(seed)
    result = {}
    for name, tensor in original.items():
        shape = target[name].shape
        if tensor.shape == shape:
            result[name] = tensor.clone()
            continue
        if tensor.ndim not in {1, 5} or tensor.shape[2:] != shape[2:]:
            raise ValueError(f"unexpected tensor change for {name}")
        if any(after not in {before, before * 2} for before, after in zip(tensor.shape[:2], shape[:2])):
            raise ValueError(f"invalid channel expansion for {name}")
        wider = tensor
        if tensor.ndim == 5 and tensor.shape[1] != shape[1]:
            wider = wider.repeat_interleave(2, dim=1) / 2
        if tensor.shape[0] != shape[0]:
            wider = wider.repeat_interleave(2, dim=0)
            if noise and wider.ndim == 5:
                shift = torch.randn(wider[::2].shape, generator=rng, dtype=wider.dtype)
                shift *= noise * wider.square().mean().sqrt()
                wider[::2] += shift
                wider[1::2] -= shift
        result[name] = wider
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--noise", type=float, default=0.002)
    parser.add_argument("--seed", type=int, default=107)
    args = parser.parse_args(argv)
    if sha256_file(args.checkpoint) != args.sha256:
        raise ValueError("initial weights do not match the retained checkpoint")

    original = build_segmenter()
    original.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True)["state_dict"], strict=True)
    wider = build_segmenter({"init_filters": 16})
    wider.load_state_dict(widen_state_dict(original.state_dict(), wider.state_dict(), noise=args.noise, seed=args.seed))
    provenance = {"source_sha256": args.sha256, "init_filters": 16, "noise_fraction": args.noise, "seed": args.seed}
    with args.out.open("xb") as file:
        torch.save({"state_dict": wider.state_dict(), "initialization": provenance}, file)
    print(json.dumps({**provenance, "output_sha256": sha256_file(args.out)}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
