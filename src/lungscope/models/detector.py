"""3D RetinaNet detector. `ARCHITECTURE.md` section 3.1.

The real run uses a ResNet-50 FPN. ``arch_args`` can request a smaller backbone so the
local gate can take one training step without a GPU.
"""

from __future__ import annotations

import torch
from monai.apps.detection.networks.retinanet_detector import RetinaNetDetector
from monai.apps.detection.networks.retinanet_network import RetinaNet, resnet_fpn_feature_extractor
from monai.apps.detection.utils.anchor_utils import AnchorGeneratorWithAnchorShape
from monai.networks.nets import resnet as resnet_nets
from torch import nn

_BACKBONES = {
    "resnet10": resnet_nets.resnet10,
    "resnet18": resnet_nets.resnet18,
    "resnet34": resnet_nets.resnet34,
    "resnet50": resnet_nets.resnet50,
}


def build_detector(arch_args: dict | None = None) -> RetinaNetDetector:
    """A RetinaNet detector. One foreground class: a nodule."""
    raw = dict(arch_args or {})
    spatial_dims = int(raw.get("spatial_dims", 3))
    num_classes = int(raw.get("num_classes", 1))
    n_input = int(raw.get("n_input_channels", 1))
    backbone_name = str(raw.get("backbone", "resnet50"))
    returned = tuple(int(v) for v in raw.get("returned_layers", (1, 2)))
    n_maps = len(returned) + 1
    scales = tuple(raw.get("feature_map_scales", (1, 2, 4)))
    shapes = tuple(tuple(int(v) for v in shape) for shape in raw.get(
        "base_anchor_shapes",
        ((6, 8, 4), (8, 6, 5), (10, 10, 6)),
    ))
    if backbone_name not in _BACKBONES:
        raise ValueError(f"unknown backbone {backbone_name!r}; choose from {sorted(_BACKBONES)}")
    if len(scales) != n_maps:
        raise ValueError(f"feature_map_scales has {len(scales)} entries; the FPN emits {n_maps}")

    stride = raw.get("conv1_t_stride", (2, 2, 1))
    if isinstance(stride, list):
        stride = tuple(int(v) for v in stride)
    kernel = raw.get("conv1_t_size", (7, 7, 7))
    if isinstance(kernel, list):
        kernel = tuple(int(v) for v in kernel)
    backbone = _BACKBONES[backbone_name](
        spatial_dims=spatial_dims,
        n_input_channels=n_input,
        conv1_t_stride=stride,
        conv1_t_size=kernel,
        feed_forward=False,
        pretrained=False,
    )
    extractor = resnet_fpn_feature_extractor(
        backbone,
        spatial_dims,
        pretrained_backbone=False,
        returned_layers=returned,
    )
    divisible = raw.get("size_divisible", (16, 16, 8))
    network = RetinaNet(
        spatial_dims,
        num_classes,
        len(shapes),
        extractor,
        size_divisible=divisible,
    )
    anchors = AnchorGeneratorWithAnchorShape(
        feature_map_scales=tuple(scales),
        base_anchor_shapes=shapes,
    )
    detector = RetinaNetDetector(network, anchors)
    configure_detector_training(detector)
    return detector


def configure_detector_training(detector: nn.Module) -> None:
    """ATSS matching and the bundle's RetinaNet sampler.

    The published ``train.json`` uses target keys ``box`` and ``label`` because that is
    what its datalist stores. This project passes ``boxes`` and ``labels``. Those names
    are not parameters in the checkpoint. The foreground class index is 0 because
    ``num_classes`` is 1 and the one-hot column is the label. The cache's ``label: 1``
    only means "this row is a nodule".

    Inference is armed with the bundle's sliding window (512×512×192, overlap 0.25) and
    score threshold 0.02. Training does not use that window; a training step feeds one
    192×192×80 patch.
    """
    detector.set_atss_matcher(num_candidates=4, center_in_gt=False)
    detector.set_hard_negative_sampler(
        batch_size_per_image=64,
        positive_fraction=0.3,
        min_neg=16,
        pool_size=20,
    )
    detector.set_target_keys(box_key="boxes", label_key="labels")
    detector.set_box_selector_parameters(
        score_thresh=0.02,
        topk_candidates_per_level=1000,
        nms_thresh=0.22,
        detections_per_img=300,
    )
    detector.set_sliding_window_inferer(
        roi_size=(512, 512, 192),
        overlap=0.25,
        sw_batch_size=1,
        mode="constant",
        device="cpu",
    )


def detection_loss(output: dict) -> torch.Tensor:
    """Sum the classification and box losses the detector returns in training mode."""
    total = None
    for value in output.values():
        if not torch.is_tensor(value):
            continue
        total = value if total is None else total + value
    if total is None:
        raise ValueError("detector training forward returned no tensor losses")
    return total


class CheckpointIncompatible(RuntimeError):
    """Bundle or resume weights do not match this RetinaNet. Nothing was loaded."""

    def __init__(self, report: dict):
        self.report = report
        super().__init__(
            "detector checkpoint incompatible: "
            f"{len(report.get('missing', []))} missing, "
            f"{len(report.get('unexpected', []))} unexpected, "
            f"{len(report.get('mismatched', []))} shape mismatches"
        )


def bundle_state_dict(blob) -> dict:
    """The parameter tensors inside a bundle file or a ``{"state_dict": ...}`` checkpoint."""
    state = blob
    if isinstance(blob, dict) and "state_dict" in blob and isinstance(blob["state_dict"], dict):
        state = blob["state_dict"]
    if not isinstance(state, dict):
        raise CheckpointIncompatible(
            {"missing": [], "unexpected": [], "mismatched": [], "reason": type(blob).__name__}
        )
    cleaned = {}
    for key, value in state.items():
        if not torch.is_tensor(value):
            continue
        name = str(key)
        if name.startswith("module."):
            name = name[len("module.") :]
        if name.startswith("network."):
            name = name[len("network.") :]
        cleaned[name] = value
    return cleaned


def compare_detector_checkpoint(model, blob) -> dict:
    """Compare bundle parameter names and shapes to ``model.network``. Does not load them.

    ``compatible`` is true only when the sets match exactly, including the backbone and both
    detection heads. A partial backbone load is not reported as success.
    """
    state = bundle_state_dict(blob)
    own = model.network.state_dict()
    missing = sorted(key for key in own if key not in state)
    unexpected = sorted(key for key in state if key not in own)
    mismatched = []
    matched = 0
    for key, value in own.items():
        if key not in state:
            continue
        if tuple(state[key].shape) != tuple(value.shape):
            mismatched.append(
                {
                    "key": key,
                    "checkpoint": [int(v) for v in state[key].shape],
                    "model": [int(v) for v in value.shape],
                }
            )
        else:
            matched += 1
    watched = (
        "feature_extractor.body.conv1.weight",
        "classification_head.cls_logits.weight",
        "classification_head.cls_logits.bias",
        "regression_head.bbox_reg.weight",
        "regression_head.bbox_reg.bias",
    )
    shapes = {}
    for key in watched:
        if key in state:
            shapes[key] = [int(v) for v in state[key].shape]
        elif key in own:
            shapes[key] = [int(v) for v in own[key].shape]
    return {
        "missing": missing,
        "unexpected": unexpected,
        "mismatched": mismatched,
        "n_model": len(own),
        "n_checkpoint": len(state),
        "n_matched": matched,
        "shapes": shapes,
        "compatible": not missing and not unexpected and not mismatched,
        "partial_load": False,
    }


def load_detector_checkpoint(model, blob) -> dict:
    """Strict-load a checkpoint that :func:`compare_detector_checkpoint` accepted.

    Incompatible backbone or head weights raise ``CheckpointIncompatible`` and the
    model is left untouched.
    """
    report = compare_detector_checkpoint(model, blob)
    if not report["compatible"]:
        raise CheckpointIncompatible(report)
    model.network.load_state_dict(bundle_state_dict(blob), strict=True)
    report["loaded_strict"] = True
    return report
