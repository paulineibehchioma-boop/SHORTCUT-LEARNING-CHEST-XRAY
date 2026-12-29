"""View-position analysis (PA vs AP): is the frontal view a confounder or a shortcut? (Section 3.8, secondary analysis)

Portable AP films differ from PA films in magnification, positioning, devices and patient mix. A model can pick up
these differences instead of the pathology, and masking regions cannot see such global cues. This module measures:

  * view alone            - how well "this is an AP film" predicts each NIH label (no model involved)
  * view signal in scores - how well each model's score predicts "AP", overall and among images WITHOUT the finding
  * AUROC by view         - pooled, PA only, AP only, and a view-standardised AUROC (compares only images of the same view)
  * masking effects by view

Every interval is a patient-level bootstrap (all images of a patient are drawn together), and every PA/AP
difference uses the SAME resamples for both views, so the difference is paired.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ------------------------------------------------------------------ fast weighted AUROC over many resamples
def auc_boots(y, s, W, chunk: int = 100) -> np.ndarray:
    """AUROC of score `s` for every row of the weight matrix W (B x n); ties count one half.

    Same result as metrics.auc_weighted(y, s, w) for each row, but the scores are sorted once.
    Replicates with no positive or no negative image (weight zero) give NaN.
    """
    y = np.asarray(y, dtype=bool)
    s = np.asarray(s, dtype=np.float64)
    n = len(y)
    order = np.argsort(s, kind="mergesort")
    ss, yo = s[order], y[order]
    new = np.r_[True, ss[1:] != ss[:-1]]
    start = np.flatnonzero(new)
    end = np.r_[start[1:], n] - 1
    gid = np.cumsum(new) - 1
    out = np.empty(W.shape[0])
    for a in range(0, W.shape[0], chunk):
        Wo = np.asarray(W[a:a + chunk][:, order], dtype=np.float64)
        wneg, wpos = Wo * ~yo, Wo * yo
        cum = np.cumsum(wneg, axis=1)
        prev = np.concatenate([np.zeros((cum.shape[0], 1)), cum[:, :-1]], axis=1)
        below = prev[:, start][:, gid]                       # negatives strictly below each image's score
        equal = (cum[:, end] - prev[:, start])[:, gid]       # negatives with exactly its score
        num = (wpos * (below + 0.5 * equal)).sum(axis=1)
        den = wpos.sum(axis=1) * wneg.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[a:a + chunk] = np.where(den > 0, num / den, np.nan)
    return out


def auc_point(y, s) -> float:
    return float(auc_boots(y, s, np.ones((1, len(y))))[0])


def mean_boots(values, W) -> np.ndarray:
    return (np.asarray(W, dtype=np.float64) @ np.asarray(values, dtype=np.float64)) / np.asarray(W).sum(axis=1)


def ci(boots, lo=2.5, hi=97.5):
    b = np.asarray(boots, dtype=float)
    b = b[np.isfinite(b)]
    if not b.size:
        return (np.nan, np.nan)
    with np.errstate(all="ignore"):
        return (float(np.percentile(b, lo)), float(np.percentile(b, hi)))


def est(point, boots) -> dict:
    lo, hi = ci(boots)
    return dict(est=float(point), lo=lo, hi=hi)


# ------------------------------------------------------------------ view-standardised AUROC
def stratified_auc_boots(y, s, view_codes, W, chunk: int = 100):
    """AUROC that only compares images of the SAME view: sum_v Wpos_v Wneg_v AUC_v / sum_v Wpos_v Wneg_v.

    Returns (stratified, per_view_boots dict). Pooled AUROC minus this value is the part of the pooled AUROC that
    comes from differences BETWEEN views (view mix), not from ranking images within a view.
    """
    y = np.asarray(y, dtype=bool)
    view_codes = np.asarray(view_codes)
    num = np.zeros(W.shape[0])
    den = np.zeros(W.shape[0])
    per = {}
    for v in np.unique(view_codes):
        sel = view_codes == v
        a = auc_boots(y[sel], np.asarray(s)[sel], W[:, sel], chunk)
        wp = W[:, sel & y].sum(axis=1).astype(np.float64)
        wn = W[:, sel & ~y].sum(axis=1).astype(np.float64)
        ok = ~np.isnan(a)
        num[ok] += (wp * wn * a)[ok]
        den[ok] += (wp * wn)[ok]
        per[v] = a
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan), per


# ------------------------------------------------------------------ table builders
from .findings import FINDINGS  # noqa: E402,F401


def analysis_role(finding: str, subset: str) -> str:
    """Section 3.5.3: cardiomegaly is analysed on PA images (primary); the other findings on all views."""
    if finding == "cardiomegaly":
        return "primary" if subset == "PA" else "secondary"
    return "primary" if subset == "all" else "secondary (view-stratified)"


def view_alone_table(rows: pd.DataFrame, W: np.ndarray) -> pd.DataFrame:
    ap = (rows["view"] == "AP").to_numpy()
    out = []
    for f in FINDINGS:
        y = rows[f].astype(bool).to_numpy()
        b = auc_boots(y, ap.astype(float), W)
        pa_p, ap_p = y[~ap].mean(), y[ap].mean()
        e = est(auc_point(y, ap.astype(float)), b)
        out.append(dict(finding=f, n_PA=int((~ap).sum()), n_AP=int(ap.sum()), n_pos_PA=int(y[~ap].sum()),
                        n_pos_AP=int(y[ap].sum()), prevalence_PA=pa_p, prevalence_AP=ap_p,
                        prevalence_ratio_AP_over_PA=ap_p / pa_p if pa_p else np.nan,
                        auroc_view_alone=e["est"], auroc_view_alone_lo=e["lo"], auroc_view_alone_hi=e["hi"]))
    return pd.DataFrame(out)


def baseline_by_view_table(model: str, rows: pd.DataFrame, base3: np.ndarray, W: np.ndarray, cols: dict) -> pd.DataFrame:
    """AUROC pooled / PA / AP, the paired AP-minus-PA difference and the view-standardised AUROC."""
    view = rows["view"].to_numpy()
    ap = view == "AP"
    out = []
    for f in FINDINGS:
        y, s = rows[f].astype(bool).to_numpy(), base3[:, cols[f]]
        boots = {"all": auc_boots(y, s, W), "PA": auc_boots(y[~ap], s[~ap], W[:, ~ap]),
                 "AP": auc_boots(y[ap], s[ap], W[:, ap])}
        pts = {"all": auc_point(y, s), "PA": auc_point(y[~ap], s[~ap]), "AP": auc_point(y[ap], s[ap])}
        strat, _ = stratified_auc_boots(y, s, view, W)
        # point estimate of the stratified AUROC from the unweighted counts
        w1 = np.ones((1, len(y)))
        strat_pt = float(stratified_auc_boots(y, s, view, w1)[0][0])
        rows_f = []
        for sub in ("all", "PA", "AP"):
            sel = np.ones(len(y), bool) if sub == "all" else (~ap if sub == "PA" else ap)
            rows_f.append(dict(model=model, finding=f, view_subset=sub, analysis_role=analysis_role(f, sub),
                               n_images=int(sel.sum()), n_pos=int(y[sel].sum()), prevalence=float(y[sel].mean()),
                               **{f"auroc_{k}": v for k, v in est(pts[sub], boots[sub]).items()}))
        d = boots["AP"] - boots["PA"]
        rows_f.append(dict(model=model, finding=f, view_subset="AP_minus_PA", analysis_role="difference",
                           n_images=len(y), n_pos=int(y.sum()), prevalence=np.nan,
                           **{f"auroc_{k}": v for k, v in est(pts["AP"] - pts["PA"], d).items()}))
        rows_f.append(dict(model=model, finding=f, view_subset="view_standardised", analysis_role="confounding check",
                           n_images=len(y), n_pos=int(y.sum()), prevalence=np.nan,
                           **{f"auroc_{k}": v for k, v in est(strat_pt, strat).items()}))
        rows_f.append(dict(model=model, finding=f, view_subset="pooled_minus_standardised",
                           analysis_role="confounding check", n_images=len(y), n_pos=int(y.sum()), prevalence=np.nan,
                           **{f"auroc_{k}": v for k, v in est(pts["all"] - strat_pt, boots["all"] - strat).items()}))
        out.extend(rows_f)
    return pd.DataFrame(out)


def view_signal_table(model: str, rows: pd.DataFrame, base3: np.ndarray, W: np.ndarray, cols: dict) -> pd.DataFrame:
    """How well the model's score predicts 'this is an AP film' (all images / only images without / with the finding)."""
    ap = (rows["view"] == "AP").to_numpy()
    out = []
    for f in FINDINGS:
        y, s = rows[f].astype(bool).to_numpy(), base3[:, cols[f]]
        row = dict(model=model, finding=f)
        for name, sel in (("all", np.ones(len(y), bool)), ("negatives", ~y), ("positives", y)):
            b = auc_boots(ap[sel], s[sel], W[:, sel])
            e = est(auc_point(ap[sel], s[sel]), b)
            row.update({f"auroc_score_predicts_AP_{name}": e["est"], f"auroc_score_predicts_AP_{name}_lo": e["lo"],
                        f"auroc_score_predicts_AP_{name}_hi": e["hi"]})
        out.append(row)
    return pd.DataFrame(out)


NON_ANATOMICAL = ["border", "corners", "marker_text", "nonanatomical"]
ANATOMICAL = ["target_masked", "target_only", "cross_masked"]


def masking_by_view_tables(model: str, rows: pd.DataFrame, store, W: np.ndarray, cols: dict,
                           min_per_class: int = 20, baseline_key=None):
    """Masking effects (black fill) by view, plus non-anatomical-versus-control excess by view.

    Returns (effects, excess). 'effects' has mean |dP| and the AUROC loss for every condition and view; for the random
    controls the value is the mean over placements. 'excess' = condition minus its area-matched control, per view, with the
    paired AP-minus-PA difference.
    """
    pos = rows["pos"].to_numpy()
    base3 = store.get(baseline_key, pos)
    ap = (rows["view"] == "AP").to_numpy()
    eff, exc = [], []
    for f in FINDINGS:
        col = cols[f]
        y_all = rows[f].astype(bool).to_numpy()
        base = base3[:, col]
        # masked scores for every condition (list of placement vectors)
        cond_scores = {}
        for c in ANATOMICAL:
            cond_scores[c] = [store.get(("black", c, f, 0), pos)[:, col]]
        places = store.placements("black", "random_area_matched", f)
        if places:
            cond_scores["random_area_matched"] = [store.get(("black", "random_area_matched", f, q), pos)[:, col]
                                                  for q in places]
        for c in NON_ANATOMICAL:
            cond_scores[c] = [store.get(("black", c, "", 0), pos)[:, col]]
            cp = store.placements("black", f"area_control_{c}", "")
            if cp:
                cond_scores[f"area_control_{c}"] = [store.get(("black", f"area_control_{c}", "", q), pos)[:, col]
                                                    for q in cp]
        per_view = {}
        for v in ("PA", "AP"):
            sel = ~ap if v == "PA" else ap
            y, Wv = y_all[sel], W[:, sel]
            enough = y.sum() >= min_per_class and (~y).sum() >= min_per_class
            base_b = auc_boots(y, base[sel], Wv) if enough else None
            base_pt = auc_point(y, base[sel]) if enough else np.nan
            res = {}
            for c, lst in cond_scores.items():
                dp_b = np.mean([mean_boots(np.abs(m[sel] - base[sel]), Wv) for m in lst], axis=0)
                dp_pt = float(np.mean([np.abs(m[sel] - base[sel]).mean() for m in lst]))
                if enough:
                    am_b = np.mean([auc_boots(y, m[sel], Wv) for m in lst], axis=0)
                    am_pt = float(np.mean([auc_point(y, m[sel]) for m in lst]))
                    loss_b, loss_pt = base_b - am_b, base_pt - am_pt
                else:
                    loss_b, loss_pt = None, np.nan
                res[c] = dict(dp_b=dp_b, dp_pt=dp_pt, loss_b=loss_b, loss_pt=loss_pt)
                eff.append(dict(model=model, finding=f, view=v, condition=c, n_images=int(sel.sum()),
                                n_pos=int(y.sum()), analysis_role=analysis_role(f, v),
                                auroc_base=base_pt, n_placements=len(lst),
                                **{f"mean_abs_dP_{k}": x for k, x in est(dp_pt, dp_b).items()},
                                **({f"auroc_loss_{k}": x for k, x in est(loss_pt, loss_b).items()} if enough
                                   else dict(auroc_loss_est=np.nan, auroc_loss_lo=np.nan, auroc_loss_hi=np.nan))))
            per_view[v] = res
        # AP - PA difference of every effect, paired
        for c in per_view["PA"]:
            a, p = per_view["AP"][c], per_view["PA"][c]
            row = dict(model=model, finding=f, view="AP_minus_PA", condition=c, n_images=len(y_all),
                       n_pos=int(y_all.sum()), analysis_role="difference", auroc_base=np.nan,
                       n_placements=np.nan)
            row.update({f"mean_abs_dP_{k}": x for k, x in est(a["dp_pt"] - p["dp_pt"], a["dp_b"] - p["dp_b"]).items()})
            if a["loss_b"] is not None and p["loss_b"] is not None:
                row.update({f"auroc_loss_{k}": x for k, x in est(a["loss_pt"] - p["loss_pt"], a["loss_b"] - p["loss_b"]).items()})
            else:
                row.update(auroc_loss_est=np.nan, auroc_loss_lo=np.nan, auroc_loss_hi=np.nan)
            eff.append(row)
        # excess of each non-anatomical condition over its control
        for c in NON_ANATOMICAL:
            k = f"area_control_{c}"
            if k not in per_view["PA"]:
                continue
            ex = {}
            for v in ("PA", "AP"):
                r, ctl = per_view[v][c], per_view[v][k]
                ex[v] = dict(dp_pt=r["dp_pt"] - ctl["dp_pt"], dp_b=r["dp_b"] - ctl["dp_b"],
                             loss_pt=(r["loss_pt"] - ctl["loss_pt"]) if r["loss_b"] is not None else np.nan,
                             loss_b=(r["loss_b"] - ctl["loss_b"]) if r["loss_b"] is not None else None)
                row = dict(model=model, finding=f, view=v, condition=c, analysis_role=analysis_role(f, v),
                           n_images=int((~ap).sum() if v == "PA" else ap.sum()))
                row.update({f"excess_abs_dP_{kk}": x for kk, x in est(ex[v]["dp_pt"], ex[v]["dp_b"]).items()})
                if ex[v]["loss_b"] is not None:
                    row.update({f"auroc_loss_beyond_control_{kk}": x
                                for kk, x in est(ex[v]["loss_pt"], ex[v]["loss_b"]).items()})
                else:
                    row.update(auroc_loss_beyond_control_est=np.nan, auroc_loss_beyond_control_lo=np.nan,
                               auroc_loss_beyond_control_hi=np.nan)
                exc.append(row)
            row = dict(model=model, finding=f, view="AP_minus_PA", condition=c, analysis_role="difference",
                       n_images=len(y_all))
            row.update({f"excess_abs_dP_{kk}": x for kk, x in est(ex["AP"]["dp_pt"] - ex["PA"]["dp_pt"],
                                                                  ex["AP"]["dp_b"] - ex["PA"]["dp_b"]).items()})
            if ex["AP"]["loss_b"] is not None and ex["PA"]["loss_b"] is not None:
                row.update({f"auroc_loss_beyond_control_{kk}": x
                            for kk, x in est(ex["AP"]["loss_pt"] - ex["PA"]["loss_pt"],
                                             ex["AP"]["loss_b"] - ex["PA"]["loss_b"]).items()})
            else:
                row.update(auroc_loss_beyond_control_est=np.nan, auroc_loss_beyond_control_lo=np.nan,
                           auroc_loss_beyond_control_hi=np.nan)
            exc.append(row)
    return pd.DataFrame(eff), pd.DataFrame(exc)


def gradcam_by_view_table(per_image: pd.DataFrame) -> pd.DataFrame:
    """Grad-CAM enrichment on positive images, split by view."""
    g = per_image[(per_image["label"] == 1) & ~per_image["cam_zero"].astype(bool)]
    out = []
    for (m, f, v), d in g.groupby(["model", "finding", "view"]):
        out.append(dict(model=m, finding=f, view=v, n_images=len(d), A_inside_median=d["A_inside"].median(),
                        E_target_median=d["E_target"].median(), E_outside_median=d["E_outside"].median(),
                        share_E_outside_gt1=float((d["E_outside"] > 1).mean()),
                        share_E_target_gt1=float((d["E_target"] > 1).mean())))
    return pd.DataFrame(out)
