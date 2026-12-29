"""Baseline evaluation metrics (Chapter Three, Sections 3.8.2, 3.10 and 3.11).

AUROC and the threshold-based rates are bootstrapped at the PATIENT level: whole patients
are resampled, so repeated images of one patient are never treated as independent.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_curve


def auc_weighted(y, s, w=None) -> float:
    """AUROC with optional sample weights; tied scores count half."""
    y = np.asarray(y, dtype=bool)
    s = np.asarray(s, dtype=float)
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=float)
    _, groups = np.unique(s, return_inverse=True)
    pos = np.bincount(groups, weights=w * y)
    neg = np.bincount(groups, weights=w * ~y)
    wp, wn = pos.sum(), neg.sum()
    if wp == 0 or wn == 0:
        return float("nan")
    below = np.cumsum(neg) - neg
    return float((pos * (below + 0.5 * neg)).sum() / (wp * wn))


def patient_weights(patient_ids, n_boot: int, seed: int) -> np.ndarray:
    """(n_boot, n_images) matrix: how often each image's patient was drawn in each resample."""
    codes, inverse = np.unique(np.asarray(patient_ids), return_inverse=True)
    rng = np.random.default_rng(seed)
    out = np.empty((n_boot, len(inverse)), dtype=np.float32)
    for b in range(n_boot):
        counts = np.bincount(rng.integers(0, len(codes), len(codes)), minlength=len(codes))
        out[b] = counts[inverse]
    return out


def auc_bootstrap(y, s, weights):
    """(point estimate, 2.5th percentile, 97.5th percentile) of the AUROC."""
    point = auc_weighted(y, s)
    boots = np.array([auc_weighted(y, s, w) for w in weights])
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return point, float(lo), float(hi)


def youden_threshold(y, s) -> float:
    """Score threshold maximising sensitivity + specificity - 1 (predict positive if score >= it)."""
    fpr, tpr, thr = roc_curve(np.asarray(y, dtype=bool), np.asarray(s, dtype=float))
    return float(thr[int(np.argmax(tpr - fpr))])


def rates_bootstrap(y, s, threshold: float, weights):
    """Sensitivity and specificity at a fixed threshold, each as (point, lo, hi)."""
    y = np.asarray(y, dtype=bool)
    pred = np.asarray(s, dtype=float) >= threshold
    out = []
    for hit, base in ((y & pred, y), (~y & ~pred, ~y)):
        point = hit.sum() / base.sum() if base.sum() else float("nan")
        with np.errstate(invalid="ignore", divide="ignore"):
            boots = (weights @ hit.astype(np.float32)) / (weights @ base.astype(np.float32))
        lo, hi = np.nanpercentile(boots, [2.5, 97.5])
        out.append((float(point), float(lo), float(hi)))
    return out


def ece(y, s, bins: int = 10) -> float:
    """Expected calibration error with equal-width probability bins."""
    y = np.asarray(y, dtype=float)
    s = np.asarray(s, dtype=float)
    idx = np.minimum((s * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(y[m].mean() - s[m].mean())
    return float(total)


def brier(y, s) -> float:
    return float(np.mean((np.asarray(s, dtype=float) - np.asarray(y, dtype=float)) ** 2))
