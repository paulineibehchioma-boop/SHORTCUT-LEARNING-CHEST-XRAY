"""Metrics for the masking experiments (Chapter Three, Sections 3.8.2, 3.8.8, 3.10, 3.11).

Everything here is paired: baseline and masked scores come from the same images, and the same patient
bootstrap weights are applied to both, so each ΔAUROC interval is a paired patient-level bootstrap.

For the area-matched random control there are several placements per image. Then:
    ΔP per image    = mean over placements
    AUROC           = mean of the per-placement AUROCs (bootstrapped jointly)
    sens/spec etc.  = mean over placements
"""
from __future__ import annotations

import numpy as np

from .metrics import auc_weighted


def _nanmean_quiet(values) -> float:
    """Mean ignoring NaN; NaN (without a warning) when every value is undefined."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    return float(v.mean()) if v.size else float("nan")


def _ci(boots) -> tuple:
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return float(lo), float(hi)


def auc_boot(y, s, W) -> np.ndarray:
    """AUROC of every bootstrap resample (rows of W = patient draw counts). Ties count half."""
    y = np.asarray(y, dtype=bool)
    _, g = np.unique(np.asarray(s, dtype=float), return_inverse=True)
    size = int(g.max()) + 1
    pos_ind, neg_ind = y.astype(np.float64), (~y).astype(np.float64)
    out = np.full(len(W), np.nan)
    for b, w in enumerate(W):
        pos = np.bincount(g, weights=w * pos_ind, minlength=size)
        neg = np.bincount(g, weights=w * neg_ind, minlength=size)
        wp, wn = pos.sum(), neg.sum()
        if wp > 0 and wn > 0:
            out[b] = (pos * (np.cumsum(neg) - neg + 0.5 * neg)).sum() / (wp * wn)
    return out


def rate_boots(hit, base, W) -> np.ndarray:
    """Bootstrap of sum(hit)/sum(base), e.g. sensitivity = true positives / positives."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return (W @ np.asarray(hit, dtype=np.float32)) / (W @ np.asarray(base, dtype=np.float32))


def mean_boots(values, W) -> np.ndarray:
    return (W @ np.asarray(values, dtype=np.float32)) / W.sum(axis=1)


def prf(y, pred) -> dict:
    """Sensitivity, specificity, precision and F1 of binary predictions."""
    y, pred = np.asarray(y, dtype=bool), np.asarray(pred, dtype=bool)
    tp, fp, fn, tn = (y & pred).sum(), (~y & pred).sum(), (y & ~pred).sum(), (~y & ~pred).sum()
    div = lambda a, b: float(a / b) if b else float("nan")  # noqa: E731
    return dict(sens=div(tp, tp + fn), spec=div(tn, tn + fp), precision=div(tp, tp + fp),
                f1=div(2 * tp, 2 * tp + fp + fn))


def _dist(prefix: str, v) -> dict:
    q25, med, q75 = np.percentile(v, [25, 50, 75])
    return {f"{prefix}_mean": float(np.mean(v)), f"{prefix}_median": float(med),
            f"{prefix}_sd": float(np.std(v, ddof=1)) if len(v) > 1 else float("nan"),
            f"{prefix}_q25": float(q25), f"{prefix}_q75": float(q75)}


# ---------------------------------------------------------------- one finding, one condition
def baseline_reference(y, base, thr: float, W) -> dict:
    pred = np.asarray(base) >= thr
    ref = dict(auc=auc_weighted(y, base), auc_boots=auc_boot(y, base, W), pred=pred, thr=thr)
    ref.update(prf(y, pred))
    yb = np.asarray(y, dtype=bool)
    ref["sens_boots"], ref["spec_boots"] = rate_boots(yb & pred, yb, W), rate_boots(~yb & ~pred, ~yb, W)
    return ref


def condition_summary(y, base, masked_list, ref: dict, W) -> dict:
    """Summarise one masking condition against the baseline. masked_list = score vectors (one per placement)."""
    y = np.asarray(y, dtype=bool)
    base = np.asarray(base, dtype=float)
    masked_list = [np.asarray(m, dtype=float) for m in masked_list]
    thr, pred_b = ref["thr"], ref["pred"]
    K = len(masked_list)

    aucs = [auc_weighted(y, m) for m in masked_list]
    boots_m = np.mean([auc_boot(y, m, W) for m in masked_list], axis=0)
    auc_m, delta = float(np.mean(aucs)), ref["auc"] - float(np.mean(aucs))
    d_boots = ref["auc_boots"] - boots_m

    signed = np.mean([m - base for m in masked_list], axis=0)
    absolute = np.mean([np.abs(m - base) for m in masked_list], axis=0)
    preds = [m >= thr for m in masked_list]
    rates = [prf(y, p) for p in preds]
    sens_boots = np.mean([rate_boots(y & p, y, W) for p in preds], axis=0)
    spec_boots = np.mean([rate_boots(~y & ~p, ~y, W) for p in preds], axis=0)

    row = dict(n_images=int(len(y)), n_pos=int(y.sum()), prevalence=float(y.mean()), n_placements=K,
               auroc_base=ref["auc"], auroc_base_lo=_ci(ref["auc_boots"])[0], auroc_base_hi=_ci(ref["auc_boots"])[1],
               auroc_masked=auc_m, auroc_masked_lo=_ci(boots_m)[0], auroc_masked_hi=_ci(boots_m)[1],
               delta_auroc=float(delta), delta_auroc_lo=_ci(d_boots)[0], delta_auroc_hi=_ci(d_boots)[1])
    row.update(_dist("dp_signed", signed))
    row.update(_dist("dp_abs", absolute))
    for tag, sel in (("pos", y), ("neg", ~y)):
        row[f"dp_signed_mean_{tag}"] = float(signed[sel].mean())
        row[f"dp_abs_mean_{tag}"] = float(absolute[sel].mean())
    row.update(threshold=float(thr),
               sens_base=ref["sens"], spec_base=ref["spec"], precision_base=ref["precision"], f1_base=ref["f1"],
               sens_masked=_nanmean_quiet([r["sens"] for r in rates]),
               sens_masked_lo=_ci(sens_boots)[0], sens_masked_hi=_ci(sens_boots)[1],
               spec_masked=_nanmean_quiet([r["spec"] for r in rates]),
               spec_masked_lo=_ci(spec_boots)[0], spec_masked_hi=_ci(spec_boots)[1],
               precision_masked=_nanmean_quiet([r["precision"] for r in rates]),
               precision_defined=float(np.mean([not np.isnan(r["precision"]) for r in rates])),
               f1_masked=_nanmean_quiet([r["f1"] for r in rates]),
               flip_rate=float(np.mean([(p != pred_b).mean() for p in preds])))
    return row


# ---------------------------------------------------------------- derived No Finding
def no_finding_predictions(scores3, thresholds3) -> np.ndarray:
    """Section 3.8.8: No Finding only when ALL three target predictions are negative (score below threshold)."""
    return (np.asarray(scores3) < np.asarray(thresholds3)[None, :]).all(axis=1)


def no_finding_summary(y_nf, scores3, thresholds3, base_scores3, W) -> dict:
    """Binary metrics of the derived No Finding call, plus how often it flips relative to baseline."""
    y = np.asarray(y_nf, dtype=bool)
    pred = no_finding_predictions(scores3, thresholds3)
    pred_b = no_finding_predictions(base_scores3, thresholds3)
    row = dict(n_images=int(len(y)), n_nf=int(y.sum()), predicted_nf_rate=float(pred.mean()),
               accuracy=float((pred == y).mean()), flip_rate=float((pred != pred_b).mean()))
    row.update(prf(y, pred))
    for name, boots in (("accuracy", mean_boots(pred == y, W)), ("flip_rate", mean_boots(pred != pred_b, W)),
                        ("sens", rate_boots(y & pred, y, W)), ("spec", rate_boots(~y & ~pred, ~y, W))):
        row[f"{name}_lo"], row[f"{name}_hi"] = _ci(boots)
    return row
