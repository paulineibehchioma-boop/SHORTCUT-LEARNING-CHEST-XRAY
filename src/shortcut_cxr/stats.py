"""Statistical tests (Chapter Three, Section 3.11).

Paired:    patient-clustered DeLong (AUROC), Wilcoxon signed-rank on patient-mean probability changes.
Unpaired:  independent DeLong, Mann-Whitney U on patient-mean attribution values.
Multiplicity: Holm step-down within a pre-specified family.
Decision rule for shortcut reliance (Section 3.11, "Operational decision rule").

Why patient-clustered: several radiographs of one patient are not independent. Without clusters the
DeLong variance below is the classical DeLong (1988) variance, so results agree with standard software.
"""
from __future__ import annotations

import numpy as np
from scipy import stats as sps


# ------------------------------------------------------------------ DeLong
def _structural_components(y, scores):
    """AUROC and the DeLong placement values of every positive (v_pos) and negative (v_neg) image.

    theta = mean(v_pos) = mean(v_neg); ties count one half.
    """
    y = np.asarray(y, dtype=bool)
    s = np.asarray(scores, dtype=float)
    pos, neg = s[y], s[~y]
    m, n = len(pos), len(neg)
    if m == 0 or n == 0:
        raise ValueError("DeLong needs at least one positive and one negative image")
    r_all = sps.rankdata(s)                      # mid-ranks, ties averaged
    r_pos = sps.rankdata(pos)
    r_neg = sps.rankdata(neg)
    v_pos = (r_all[y] - r_pos) / n               # share of negatives below each positive
    v_neg = 1.0 - (r_all[~y] - r_neg) / m        # share of positives above each negative
    return float(v_pos.mean()), v_pos, v_neg


def _influence(y, scores):
    """Per-image influence of each image on the AUROC (positives scaled by 1/m, negatives by 1/n)."""
    y = np.asarray(y, dtype=bool)
    theta, v_pos, v_neg = _structural_components(y, scores)
    m, n = len(v_pos), len(v_neg)
    u = np.empty(len(y))
    u[y] = (v_pos - theta) / m
    u[~y] = (v_neg - theta) / n
    return theta, u, m, n


def _variance(u, y, m, n, groups):
    """Variance of the AUROC (or of a difference of AUROCs, when u is a difference of influences)."""
    y = np.asarray(y, dtype=bool)
    if groups is None:                            # classical DeLong: unbiased variance within each class
        return (np.sum(u[y] ** 2) * m / (m - 1) if m > 1 else np.nan) + \
               (np.sum(u[~y] ** 2) * n / (n - 1) if n > 1 else np.nan)
    codes = np.unique(np.asarray(groups), return_inverse=True)[1]
    per_group = np.bincount(codes, weights=u)     # an image's influence is summed within its patient
    g = len(per_group)
    return float(np.sum(per_group ** 2) * g / (g - 1)) if g > 1 else np.nan


def _z_test(a1, a2, var) -> dict:
    """z test of an AUROC difference. A zero variance (e.g. one AUROC is exactly 1.0 and the other is a
    constant score) is a degenerate case: any non-zero difference gets p = 0, no difference gets p = 1."""
    diff = float(a1 - a2)
    if var != var:
        return dict(auc1=a1, auc2=a2, diff=diff, se=np.nan, z=np.nan, p=np.nan)
    se = float(np.sqrt(max(var, 0.0)))
    if se == 0.0:
        return dict(auc1=a1, auc2=a2, diff=diff, se=0.0, z=np.nan if diff == 0 else float(np.sign(diff) * np.inf),
                    p=1.0 if diff == 0 else 0.0)
    z = diff / se
    return dict(auc1=a1, auc2=a2, diff=diff, se=se, z=float(z), p=float(2 * sps.norm.sf(abs(z))))


def delong_paired(y, s1, s2, groups=None) -> dict:
    """Compare the AUROCs of two score vectors on the SAME images (e.g. baseline vs masked)."""
    y = np.asarray(y, dtype=bool)
    a1, u1, m, n = _influence(y, s1)
    a2, u2, _, _ = _influence(y, s2)
    var = _variance(u1 - u2, y, m, n, groups)
    return _z_test(a1, a2, var)


def delong_vs_controls(y, s_cond, controls, groups=None) -> dict:
    """AUROC of `s_cond` minus the MEAN AUROC of several control score vectors, all on the same images.

    Used for "does this masking condition lose more discrimination than an area-matched random mask?",
    where the control is repeated at several random placements. Averaging AUROCs is linear, so the
    influence of an image on the averaged control is the average of its influences; the variance of the
    difference then follows exactly as in delong_paired (and with one control it IS delong_paired).
    auc1 = condition, auc2 = mean control; diff = auc1 - auc2.
    """
    y = np.asarray(y, dtype=bool)
    a_c, u_c, m, n = _influence(y, s_cond)
    aucs, infl = [], []
    for s in controls:
        a, u, _, _ = _influence(y, s)
        aucs.append(a)
        infl.append(u)
    if not aucs:
        raise ValueError("need at least one control score vector")
    var = _variance(u_c - np.mean(infl, axis=0), y, m, n, groups)
    return _z_test(a_c, float(np.mean(aucs)), var)


def delong_independent(y1, s1, y2, s2, groups1=None, groups2=None) -> dict:
    """Compare AUROCs from two DIFFERENT image sets (e.g. NIH vs Nigerian)."""
    a1, u1, m1, n1 = _influence(y1, s1)
    a2, u2, m2, n2 = _influence(y2, s2)
    v1 = _variance(u1, np.asarray(y1, dtype=bool), m1, n1, groups1)
    v2 = _variance(u2, np.asarray(y2, dtype=bool), m2, n2, groups2)
    return _z_test(a1, a2, v1 + v2)


# ------------------------------------------------------------------ rank tests on patient means
def patient_means(values, patient_ids):
    """Average a per-image value within each patient (one independent number per patient)."""
    codes, inv = np.unique(np.asarray(patient_ids), return_inverse=True)
    sums = np.bincount(inv, weights=np.asarray(values, dtype=float))
    counts = np.bincount(inv)
    return sums / counts


def rank_biserial_paired(d) -> float:
    """Matched-pairs rank-biserial correlation: (rank sum of positive - negative) / total rank sum."""
    d = np.asarray(d, dtype=float)
    d = d[d != 0]
    if d.size == 0:
        return float("nan")
    ranks = sps.rankdata(np.abs(d))
    return float((ranks[d > 0].sum() - ranks[d < 0].sum()) / ranks.sum())


def wilcoxon_paired(delta, patient_ids) -> dict:
    """Wilcoxon signed-rank test of paired probability changes, on patient-mean changes."""
    delta = np.asarray(delta, dtype=float)
    pm = patient_means(delta, patient_ids)
    nz = pm[pm != 0]
    out = dict(n_patients=int(len(pm)), n_nonzero=int(len(nz)), median_patient_change=float(np.median(pm)),
               rank_biserial=rank_biserial_paired(pm))
    if len(nz) < 10:
        return dict(out, statistic=np.nan, p=np.nan)
    res = sps.wilcoxon(pm, zero_method="wilcox", alternative="two-sided")
    return dict(out, statistic=float(res.statistic), p=float(res.pvalue))


def mannwhitney_independent(x, patients_x, y, patients_y) -> dict:
    """Mann-Whitney U on patient-mean values of two independent datasets."""
    a, b = patient_means(x, patients_x), patient_means(y, patients_y)
    res = sps.mannwhitneyu(a, b, alternative="two-sided", method="auto")
    u1 = float(res.statistic)
    return dict(n1=int(len(a)), n2=int(len(b)), U=u1, p=float(res.pvalue),
                prob_superiority=u1 / (len(a) * len(b)),
                rank_biserial=2 * u1 / (len(a) * len(b)) - 1,
                median1=float(np.median(a)), median2=float(np.median(b)))


# ------------------------------------------------------------------ multiplicity
def holm_adjust(p) -> np.ndarray:
    """Holm step-down adjusted p-values (NaN stays NaN and is not counted)."""
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    m = len(pv)
    if m == 0:
        return out
    order = np.argsort(pv)
    adj = np.minimum(1.0, (m - np.arange(m)) * pv[order])
    adj = np.maximum.accumulate(adj)
    res = np.empty(m)
    res[order] = adj
    out[ok] = res
    return out


# ------------------------------------------------------------------ decision rule
def shortcut_decision(p_adj_dp, p_adj_auc, median_abs_dp, delta_auroc, median_e_outside=None,
                      alpha=0.05, dp_min=0.10, auc_min=0.05,
                      exceeds_control_dp=None, exceeds_control_auc=None) -> dict:
    """Section 3.11 operational decision rule for ONE non-anatomical condition (model x finding).

    Evidence consistent with shortcut reliance when
        (Holm-adjusted p < alpha for the probability change AND median |dP| >= dp_min)   OR
        (Holm-adjusted p < alpha for the AUROC change       AND AUROC reduction >= auc_min)
    AND, when the area-matched random control is available, the same kind of effect is significantly
    LARGER than the effect of hiding an equally large random piece of the image
    (exceeds_control_dp / exceeds_control_auc, each True / False; None = no control available, not required).
    Grad-CAM E_outside > 1 (median over positive images) is corroborative only.
    `flagged_uncontrolled` is the rule without the control, kept so the effect of the control can be reported.
    """
    sig_dp = bool(p_adj_dp == p_adj_dp and p_adj_dp < alpha)
    sig_auc = bool(p_adj_auc == p_adj_auc and p_adj_auc < alpha)
    by_dp = sig_dp and bool(median_abs_dp >= dp_min)
    by_auc = sig_auc and bool(delta_auroc >= auc_min)
    uncontrolled = by_dp or by_auc
    if exceeds_control_dp is None and exceeds_control_auc is None:
        flagged = uncontrolled
    else:
        ok_dp = True if exceeds_control_dp is None else bool(exceeds_control_dp)
        ok_auc = True if exceeds_control_auc is None else bool(exceeds_control_auc)
        flagged = (by_dp and ok_dp) or (by_auc and ok_auc)
    corroborated = None if median_e_outside is None or median_e_outside != median_e_outside \
        else bool(median_e_outside > 1.0)
    if not uncontrolled:
        label = "no evidence of shortcut reliance"
    elif not flagged:
        label = "effect not larger than an area-matched random mask (not attributed to non-anatomical content)"
    elif corroborated:
        label = "consistent with shortcut reliance (corroborated by Grad-CAM)"
    else:
        label = "consistent with shortcut reliance"
    return dict(sig_dp=sig_dp, sig_auc=sig_auc, flag_by_dp=by_dp, flag_by_auc=by_auc,
                flagged_uncontrolled=uncontrolled, flagged=flagged,
                gradcam_corroborates=corroborated, decision=label)
