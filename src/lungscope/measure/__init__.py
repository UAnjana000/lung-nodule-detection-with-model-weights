"""Measurement: position, diameter and volume from a mask, by geometry only.

`STEPS.md` step 07. The engine is not a model: every number is a function of the mask
and the geometry that produced it, so the same lesion measured in a 128-cube crop and in
the source scan agrees to the millimetre. That is only true because all conversions go
through :mod:`lungscope.io.geometry`; nothing here repeats index arithmetic.
"""

from __future__ import annotations

from lungscope.measure import geometry
from lungscope.measure.geometry import MEASUREMENT_KEYS, measure_nodule

__all__ = ["MEASUREMENT_KEYS", "geometry", "measure_nodule"]
