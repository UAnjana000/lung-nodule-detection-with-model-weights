"""Free-response ROC for the detector.

A hit is a predicted centre within ``diameter_mm / 2`` of a true centre. Predictions are
matched greedily in descending score, and each truth is used at most once. A prediction
that misses every truth but lands in an ignore region (a 1–2 reader nodule) is neither a
hit nor a false positive.

Centres passed to :func:`compute_froc` are LPS millimetres. Detector-cache boxes are stored
in RAS (``LPS_TO_RAS = diag(-1, -1, 1)``). Convert them with :func:`ras_point_to_lps`
before scoring. The matrix is its own inverse.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

#: ``(x, y, z)`` LPS to ``(x, y, z)`` RAS. Same matrix as the detector cache.
LPS_TO_RAS = np.diag([-1.0, -1.0, 1.0])

#: The seven operating points `STEPS.md` step 09 asks for, in false positives per scan.
FP_PER_SCAN = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)


def ras_point_to_lps(point) -> np.ndarray:
    """Map one RAS ``(x, y, z)`` millimetre point back to LPS."""
    vector = np.asarray(point, dtype=np.float64).reshape(3)
    return LPS_TO_RAS @ vector


def compute_froc(predictions, truths, ignores, *, scan_count: int | None = None) -> dict:
    """Sensitivity at each false-positive rate in :data:`FP_PER_SCAN`.

    ``predictions`` items need ``series_uid``, ``score`` and ``center_xyz`` (LPS mm).
    ``truths`` and ``ignores`` items need ``series_uid``, ``center_xyz`` and
    ``diameter_mm``. The scan count is the union of series ids in the three lists, which
    ``scan_count``, when set, is the denominator instead of the number of series that
    happen to appear in the three lists. Validation uses it so empty scans still count.

    The returned dict has ``sensitivity_at`` keyed by those rates, plus ``fp_per_scan``
    and ``sensitivity`` as parallel lists in the same order.
    """
    predictions = list(predictions)
    truths = list(truths)
    ignores = list(ignores)

    truths_by_scan: dict[str, list[dict]] = defaultdict(list)
    ignores_by_scan: dict[str, list[dict]] = defaultdict(list)
    scans: set[str] = set()
    for item in truths:
        scans.add(str(item["series_uid"]))
        truths_by_scan[str(item["series_uid"])].append(item)
    for item in ignores:
        scans.add(str(item["series_uid"]))
        ignores_by_scan[str(item["series_uid"])].append(item)
    for item in predictions:
        scans.add(str(item["series_uid"]))

    denominator = max(len(scans), 1) if scan_count is None else max(int(scan_count), 1)
    n_truths = len(truths)
    used: set[tuple[str, int]] = set()
    curve: list[tuple[float, float]] = []
    true_positives = 0
    false_positives = 0

    ordered = sorted(predictions, key=lambda item: float(item["score"]), reverse=True)
    for prediction in ordered:
        scan = str(prediction["series_uid"])
        centre = np.asarray(prediction["center_xyz"], dtype=np.float64).reshape(3)
        match = _closest_unused(centre, truths_by_scan[scan], scan, used)
        if match is not None:
            used.add((scan, match))
            true_positives += 1
            counted = True
        elif _within_any(centre, ignores_by_scan[scan]):
            counted = False
        else:
            false_positives += 1
            counted = True
        if counted and n_truths:
            curve.append((false_positives / denominator, true_positives / n_truths))

    sensitivity = [_sensitivity_at(curve, rate) for rate in FP_PER_SCAN]
    return {
        "fp_per_scan": list(FP_PER_SCAN),
        "sensitivity": sensitivity,
        "sensitivity_at": {rate: value for rate, value in zip(FP_PER_SCAN, sensitivity)},
        "n_scans": denominator,
        "n_truths": n_truths,
        "n_predictions": len(predictions),
    }


def _radius_mm(item: dict) -> float:
    if "diameter_mm" in item:
        return float(item["diameter_mm"]) / 2.0
    return float(item["radius_mm"])


def _closest_unused(centre: np.ndarray, candidates: list[dict], scan: str, used: set) -> int | None:
    best_index = None
    best_distance = float("inf")
    for index, candidate in enumerate(candidates):
        if (scan, index) in used:
            continue
        distance = float(np.linalg.norm(centre - np.asarray(candidate["center_xyz"], dtype=np.float64)))
        if distance <= _radius_mm(candidate) and distance < best_distance:
            best_index = index
            best_distance = distance
    return best_index


def _within_any(centre: np.ndarray, regions: list[dict]) -> bool:
    for region in regions:
        distance = float(np.linalg.norm(centre - np.asarray(region["center_xyz"], dtype=np.float64)))
        if distance <= _radius_mm(region):
            return True
    return False


def _sensitivity_at(curve: list[tuple[float, float]], rate: float) -> float:
    """Highest sensitivity among operating points whose FP/scan is at or below ``rate``."""
    eligible = [sensitivity for fps, sensitivity in curve if fps <= rate + 1e-12]
    return max(eligible) if eligible else 0.0
