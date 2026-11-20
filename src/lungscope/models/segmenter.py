"""3D SegResNet segmenter. `ARCHITECTURE.md` section 3.2."""

from __future__ import annotations

from monai.networks.nets import SegResNet


def build_segmenter(arch_args: dict | None = None) -> SegResNet:
    """MONAI ``SegResNet`` with one input channel and one logit channel.

    ``arch_args`` overrides the defaults (filter count, block depth). The published
    network uses the defaults; tests pass a smaller net.
    """
    args = {
        "spatial_dims": 3,
        "in_channels": 1,
        "out_channels": 1,
    }
    for key, value in dict(arch_args or {}).items():
        if key in {"blocks_down", "blocks_up"} and isinstance(value, list):
            value = tuple(value)
        args[key] = value
    return SegResNet(**args)
