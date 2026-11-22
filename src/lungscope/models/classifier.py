"""3D ResNet-18 classifier. `ARCHITECTURE.md` section 3.3.

A 64³ input must still be 8³ at ``layer4``. The first convolution keeps stride 1 and
``maxpool`` is ``Identity``, so the only downsamples are the three residual stages.
"""

from __future__ import annotations

import torch
from monai.networks.nets import resnet18
from torch import nn
from torch.nn.functional import instance_norm


class PerCropEvalBatchNorm3d(nn.BatchNorm3d):
    """Retain the training BN path and normalize each crop independently at evaluation."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            return super().forward(x)
        return instance_norm(x, weight=self.weight, bias=self.bias, eps=self.eps)


class CenterFeaturePool(nn.Module):
    """Average a central cube from the 8³ layer4 feature map."""

    def __init__(self, size: int):
        super().__init__()
        self.size = size

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if any(axis < self.size for axis in features.shape[-3:]):
            raise ValueError("classifier crop is too small for centered feature pooling")
        starts = [(axis - self.size) // 2 for axis in features.shape[-3:]]
        slices = tuple(slice(start, start + self.size) for start in starts)
        return features[(..., *slices)].mean(dim=(2, 3, 4), keepdim=True)


def build_classifier(arch_args: dict | None = None) -> nn.Module:
    """MONAI 3D ``resnet18`` with two input channels and a ``Linear(512, 4)`` head."""
    args = {
        "spatial_dims": 3,
        "n_input_channels": 2,
        "num_classes": 4,
        "conv1_t_stride": (1, 1, 1),
        "pretrained": False,
    }
    overrides = dict(arch_args or {})
    normalization = overrides.pop("evaluation_normalization", "running")
    pooled_size = overrides.pop("pooled_feature_size", None)
    if normalization not in {"running", "per_crop"}:
        raise ValueError("unsupported classifier evaluation normalization")
    for key, value in overrides.items():
        if key == "conv1_t_stride" and isinstance(value, list):
            value = tuple(int(v) for v in value)
        args[key] = value
    model = resnet18(**args)
    model.maxpool = nn.Identity()
    if pooled_size is not None:
        if not isinstance(pooled_size, int) or not 1 <= pooled_size <= 8:
            raise ValueError("classifier pooled feature size must be between one and eight")
        model.avgpool = CenterFeaturePool(pooled_size)
    if normalization == "per_crop":
        for parent in model.modules():
            for name, layer in parent.named_children():
                if type(layer) is nn.BatchNorm3d:
                    replacement = PerCropEvalBatchNorm3d(layer.num_features, eps=layer.eps, momentum=layer.momentum)
                    replacement.load_state_dict(layer.state_dict())
                    setattr(parent, name, replacement)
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
