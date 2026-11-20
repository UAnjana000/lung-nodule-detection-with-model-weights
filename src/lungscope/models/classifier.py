"""3D ResNet-18 classifier. `ARCHITECTURE.md` section 3.3.

A 64³ input must still be 8³ at ``layer4``. The first convolution keeps stride 1 and
``maxpool`` is ``Identity``, so the only downsamples are the three residual stages.
"""

from __future__ import annotations

import torch
from monai.networks.nets import resnet18
from torch import nn


def build_classifier(arch_args: dict | None = None) -> nn.Module:
    """MONAI 3D ``resnet18`` with two input channels and a ``Linear(512, 4)`` head."""
    args = {
        "spatial_dims": 3,
        "n_input_channels": 2,
        "num_classes": 4,
        "conv1_t_stride": (1, 1, 1),
        "pretrained": False,
    }
    for key, value in dict(arch_args or {}).items():
        if key == "conv1_t_stride" and isinstance(value, list):
            value = tuple(int(v) for v in value)
        args[key] = value
    model = resnet18(**args)
    model.maxpool = nn.Identity()
    return model


def split_outputs(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(solidity_probs (B, 3), calc_prob (B,))`` from the 4-logit tensor.

    Softmax over ground-glass, part-solid and solid. Sigmoid on calcification.
    """
    if logits.ndim != 2 or logits.shape[1] != 4:
        raise ValueError(f"expected logits (B, 4), got {tuple(logits.shape)}")
    solidity = torch.softmax(logits[:, :3], dim=-1)
    calcification = torch.sigmoid(logits[:, 3])
    return solidity, calcification
