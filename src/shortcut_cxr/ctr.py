"""Cardiothoracic ratio (CTR) from the CheXmask heart and lung masks: a simple, non-AI cardiomegaly baseline.

    CTR = widest horizontal extent of the heart mask / widest horizontal extent of the two lung masks together

Computed on the 224 x 224 model grid (a ratio, so the scale cancels; the resolution is about 0.4% of the image width).
It answers two questions: (1) do the frozen models beat a one-number geometric rule for cardiomegaly?
(2) are the heart masks sensible where it matters? If the CTR separates cardiomegaly positives from negatives clearly
above chance, the masks carry real information about heart size. CTR is only meaningful on PA films (AP films magnify
the heart), so PA is the primary reading.
"""
from __future__ import annotations

import numpy as np


def horizontal_extent(mask: np.ndarray) -> np.ndarray:
    """Width in pixels (last occupied column - first + 1) of every mask in a (B, H, W) boolean batch; NaN if empty."""
    m = np.asarray(mask, dtype=bool)
    cols = m.any(axis=1)                                   # (B, W)
    present = cols.any(axis=1)
    first = np.argmax(cols, axis=1)
    last = cols.shape[1] - 1 - np.argmax(cols[:, ::-1], axis=1)
    width = (last - first + 1).astype(float)
    width[~present] = np.nan
    return width


def cardiothoracic_ratio(heart: np.ndarray, lungs: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return horizontal_extent(heart) / horizontal_extent(lungs)


PLAUSIBLE = (0.30, 0.90)     # outside this range the masks are suspect (a CTR below 0.3 or above 0.9 is not credible)
