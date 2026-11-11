"""Preprocessing: HU windowing, model inputs, cache construction and lung masks.

`STEPS.md` step 06. Everything here is deterministic and reads its numbers from
`configs/preprocess.yaml`, so training and inference produce identical tensors.
"""

from __future__ import annotations

from lungscope.preprocess import lungmask, pipeline

__all__ = ["lungmask", "pipeline"]
