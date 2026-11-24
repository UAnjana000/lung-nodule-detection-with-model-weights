"""Analyze a chest CT using the published weights and their recorded preprocessing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import nibabel as nib
import numpy as np
import torch
from pydantic import BaseModel, ConfigDict

from lungscope.eval.froc import ras_point_to_lps
from lungscope.explain.gradcam import cam_inside_mask_ratio, classifier_cams, TARGETS
from lungscope.io.geometry import crop_roi, voxel_to_world, world_to_voxel
from lungscope.io.load import load_scan
from lungscope.measure.geometry import _largest_component, measure_nodule
from lungscope.models.classifier import split_outputs
from lungscope.preprocess.lungmask import (
    LungMaskParameters,
    candidate_box_contacts_lung,
    candidate_in_lung,
    describe_location,
    lung_mask,
    split_sides,
)
from lungscope.preprocess.pipeline import _ras_geometry, window_hu
from lungscope.settings import get_settings
from lungscope.train.detector import _prediction_centres, prepare_detector_image
from lungscope.weights.registry import load_weights

MODEL_NAMES = ("detector", "segmenter", "classifier")
Point = tuple[float, float, float]


class Measurement(BaseModel):
    position_mm: Point
    diameter_long_mm: float
    diameter_short_mm: float
    diameter_mean_mm: float
    volume_mm3: float
    bbox_mm: tuple[Point, Point]


class Nodule(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    nodule_id: int
    position_mm: Point
    detector_position_mm: Point
    coordinate_system: Literal["DICOM_LPS"] = "DICOM_LPS"
    source_slice_index: int
    location: str
    measurement: Measurement | None
    diameter_long_mm: float | None
    diameter_short_mm: float | None
    diameter_mean_mm: float | None
    volume_mm3: float | None
    solidity: Literal["ggo", "part-solid", "solid"]
    solidity_probs: dict[str, float]
    calcification: bool
    calcification_prob: float
    detection_confidence: float
    cam_inside_mask_ratio: dict[str, float]
    model_versions: dict[str, str]
    quality_flags: list[str]


class Result(BaseModel):
    source_format: Literal["dicom", "mhd"]
    source_shape_zyx: tuple[int, int, int]
    source_spacing_xyz: Point
    model_versions: dict[str, str]
    weights_sha256: dict[str, str]
    nodules: list[Nodule]


class Pipeline:
    def __init__(self, models: dict, entries: dict, versions: dict, device: torch.device):
        self.models = models
        self.entries = entries
        self.versions = versions
        self.device = device

    @classmethod
    def load(cls, device: str | None = None) -> Pipeline:
        manifest = json.loads((get_settings().weights_dir / "MANIFEST.json").read_text(encoding="utf-8"))
        versions = {name: manifest[name]["active"] for name in MODEL_NAMES}
        entries = {name: manifest[name]["versions"][version] for name, version in versions.items()}
        if device is None:
            # The archived RetinaNet inference window consumed about 10 GiB on the phantom.
            sufficiently_large = torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory >= 12 * 1024**3
            device = "cuda" if sufficiently_large else "cpu"
        target = torch.device(device)
        models = {}
        for name, version in versions.items():
            model, _ = load_weights(name, version)
            models[name] = model.to(target).eval()
        return cls(models, entries, versions, target)

    def detect(self, scan) -> list[dict]:
        entry = self.entries["detector"]
        pre = entry["preprocessing"]
        array, affine = _ras_geometry(scan, pre["spacing_xyz"])
        image = nib.as_closest_canonical(nib.Nifti1Image(array, affine))
        hu = np.asarray(image.dataobj)
        scaled = window_hu(hu, *pre["window"])
        inputs = prepare_detector_image(scaled, device=self.device)
        with torch.inference_mode():
            predictions = self.models["detector"](inputs, use_inferer=True)
        threshold = float(entry.get("thresholds", {}).get("score", 0.02))
        rows = _prediction_centres(predictions, image.affine, scan.series_uid,
                                   include_boxes=pre.get("lung_candidate_box_contact", False))
        return [row for row in rows
                if row["score"] >= threshold]

    def analyze_scan(self, path, out_dir, progress=None) -> Result:
        """Save case metadata and aligned CT, mask and classifier CAM arrays."""
        report = progress or (lambda _stage: None)
        report("Loading scan")
        scan = load_scan(path)
        report("Detecting nodules")
        candidates = self.detect(scan)
        output = Path(out_dir)
        output.mkdir(parents=True, exist_ok=True)
        nodules = []
        if candidates:
            report("Identifying lungs")
            preprocessing = self.entries["detector"]["preprocessing"]
            parameters = LungMaskParameters(**preprocessing.get("lung_mask", {}))
            margin = float(preprocessing.get("lung_candidate_margin_mm", 0.0))
            box_contact = preprocessing.get("lung_candidate_box_contact", False)
            lungs = lung_mask(scan, config=parameters)
            sides = split_sides(lungs, scan=scan)
            for candidate in sorted(candidates, key=lambda value: value["score"], reverse=True):
                centre = candidate["center_xyz"]
                retained = candidate_in_lung(scan, lungs, centre, margin_mm=margin)
                if box_contact and not retained:
                    retained = candidate_box_contacts_lung(
                        scan, lungs, candidate["box_voxel_xyz"], candidate["box_lps_affine"],
                    )
                if not retained:
                    continue
                nodule_id = len(nodules) + 1
                report(f"Analyzing nodule {nodule_id}")
                nodules.append(self._analyze_nodule(scan, centre, candidate["score"], nodule_id, output, lungs, sides))
        result = Result(
            source_format=scan.source_format,
            source_shape_zyx=scan.shape_zyx, source_spacing_xyz=scan.spacing_xyz,
            model_versions=self.versions, weights_sha256={name: entry["sha256"] for name, entry in self.entries.items()},
            nodules=nodules,
        )
        partial = output / "result.tmp"
        partial.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
        partial.replace(output / "result.json")
        return result

    def _analyze_nodule(self, scan, centre, score, nodule_id, output, lungs, sides):
        segment_entry = self.entries["segmenter"]
        segment_pre = segment_entry["preprocessing"]
        classifier_entry = self.entries["classifier"]
        classifier_pre = classifier_entry["preprocessing"]
        size = int(segment_pre["input_size"])
        board_size = int(classifier_pre["input_size"])
        spacing = tuple(segment_pre.get("spacing_xyz", (1.0, 1.0, 1.0)))
        if spacing != (1.0, 1.0, 1.0) or tuple(classifier_pre.get("spacing_xyz", spacing)) != spacing:
            raise ValueError("released segmentation and classifier crops must share the 1 mm grid")
        if board_size != 64 or size < board_size or (size - board_size) % 2:
            raise ValueError("released crop sizes cannot produce aligned 64³ CAM views")
        roi = crop_roi(scan, centre, size, spacing, pad_hu=int(segment_pre.get("pad_hu", -1000)))
        x = torch.as_tensor(window_hu(roi.array, *segment_pre["window"]), device=self.device)[None, None]
        threshold = float(segment_entry.get("thresholds", {}).get("mask", 0.5))
        with torch.inference_mode():
            mask = self.models["segmenter"](x).sigmoid()[0, 0].cpu().numpy() >= threshold
        component = _largest_component(mask)
        measurement = measure_nodule(component, roi) if component is not None else None
        final_position = measurement["position_mm"] if measurement else tuple(centre)
        first = (size - board_size) // 2
        sl = slice(first, first + board_size)
        ct = roi.array[sl, sl, sl]
        board_mask = component[sl, sl, sl] if component is not None else np.zeros_like(ct, dtype=bool)
        classifier_x = np.stack([window_hu(ct, *window) for window in classifier_pre["windows"]])
        logits, cams = classifier_cams(self.models["classifier"], classifier_x)
        solidity, calcification = split_outputs(logits)
        solidity_probs = {name: float(value) for name, value in zip(TARGETS[:3], solidity[0])}
        solidity_name = max(solidity_probs, key=solidity_probs.get).replace("_", "-")
        calcification_prob = float(calcification[0])
        ratio = {name: cam_inside_mask_ratio(cam, board_mask, spacing) for name, cam in cams.items()}
        center_idx = int(np.clip(round(world_to_voxel(scan, final_position)[0]), 0, scan.shape_zyx[0] - 1))
        flags = [] if measurement else ["empty_segmentation"]
        if any(not np.ptp(cam) for cam in cams.values()):
            flags.append("constant_gradcam")
        directory = output / f"nodule-{nodule_id:03d}"
        directory.mkdir(exist_ok=True)
        geometry = {"spacing_xyz": spacing, "origin_xyz": voxel_to_world(roi, (first,) * 3), "direction": roi.direction}
        np.savez_compressed(directory / "ct.npz", array=ct, **geometry)
        np.savez_compressed(directory / "mask.npz", array=board_mask, **geometry)
        for target, array in cams.items():
            np.savez_compressed(directory / f"cam_{target}.npz", array=array, **geometry)
        keys = ("diameter_long_mm", "diameter_short_mm", "diameter_mean_mm", "volume_mm3")
        return Nodule(
            nodule_id=nodule_id, position_mm=final_position, detector_position_mm=tuple(centre),
            source_slice_index=center_idx,
            location=describe_location(scan, lungs, final_position, sides=sides),
            measurement=measurement, **{key: measurement[key] if measurement else None for key in keys},
            solidity=solidity_name, solidity_probs=solidity_probs,
            calcification=calcification_prob >= float(classifier_entry["thresholds"]["calcification"]),
            calcification_prob=calcification_prob, detection_confidence=score, cam_inside_mask_ratio=ratio,
            model_versions=self.versions, quality_flags=flags,
        )
