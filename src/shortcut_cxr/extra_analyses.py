"""Extra analyses from the saved masking scores (no model is run): Section 3.8.6, 3.8.7 and 3.9.

  target_vs_random_table      does hiding the TARGET region lose more than hiding a random area of the same size?
                              (probability and AUROC, with confidence intervals; all views, PA, AP, and view-standardised)
  standardised_masking_table  masking effects on the view-standardised AUROC (removes the PA/AP mix, important for pneumonia)
  fill_robustness_tables      the anatomical conclusions under mean-grey and blur fills (the 8,013-image fill subset)
  retained_discrimination_table  (AUROC_masked - 0.5) / (AUROC_base - 0.5): descriptive, flagged when the baseline is near 0.5
  gradcam_masking_table       does a larger Grad-CAM enrichment go with a larger score drop when that region is hidden?

All intervals are patient-level bootstraps; all comparisons between conditions use the SAME resamples, so they are paired.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps

from .view_analysis import FINDINGS, auc_boots, auc_point, est, mean_boots, stratified_auc_boots

ANATOMICAL = ["target_masked", "target_only", "cross_masked"]
NON_ANATOMICAL = ["border", "corners", "marker_text", "nonanatomical"]
HEADROOM_MIN = 0.10          # baseline AUROC must be at least 0.60 for a retained-discrimination ratio to be reliable


def scores(store, pos, fill, cond, fkey, col):
    """List of masked-score vectors, one per placement."""
    return [store.get((fill, cond, fkey, p), pos)[:, col] for p in store.placements(fill, cond, fkey)]


def _subsets(rows):
    ap = (rows["view"] == "AP").to_numpy()
    return {"all": np.ones(len(rows), bool), "PA": ~ap, "AP": ap}


def _auc_fns(y, W, view, standardised):
    if standardised:
        one = np.ones((1, len(y)))
        return (lambda s: stratified_auc_boots(y, s, view, W)[0],                      # noqa: E731
                lambda s: float(stratified_auc_boots(y, s, view, one)[0][0]))
    return lambda s: auc_boots(y, s, W), lambda s: auc_point(y, s)


def base_auc(y, base, W, view=None, standardised=False, min_per_class=20):
    """Baseline AUROC (point, bootstraps), computed once and shared by every condition of the same subset."""
    if y.sum() < min_per_class or (~y).sum() < min_per_class:
        return None
    auc_fn, pt_fn = _auc_fns(y, W, view, standardised)
    return pt_fn(base), auc_fn(base)


def _effect(y, base, lst, W, view=None, standardised=False, min_per_class=20, base_pre="compute"):
    """Mean |dP| and AUROC loss (with bootstraps) for one condition (the mean over placements for random controls).

    base_pre: (point, bootstraps) from base_auc(), or None when there are too few images, or "compute" to do it here."""
    dp_b = np.mean([mean_boots(np.abs(m - base), W) for m in lst], axis=0)
    dp_pt = float(np.mean([np.abs(m - base).mean() for m in lst]))
    if isinstance(base_pre, str):
        base_pre = base_auc(y, base, W, view, standardised, min_per_class)
    if base_pre is None:
        return dict(dp_pt=dp_pt, dp_b=dp_b, loss_pt=np.nan, loss_b=None, auc_pt=np.nan, auc_b=None, base_pt=np.nan, base_b=None)
    auc_fn, pt_fn = _auc_fns(y, W, view, standardised)
    base_pt, base_b = base_pre
    auc_b = np.mean([auc_fn(m) for m in lst], axis=0)
    auc_pt = float(np.mean([pt_fn(m) for m in lst]))
    return dict(dp_pt=dp_pt, dp_b=dp_b, loss_pt=base_pt - auc_pt, loss_b=base_b - auc_b, auc_pt=auc_pt, auc_b=auc_b,
                base_pt=base_pt, base_b=base_b)


def _contrast_row(meta: dict, t: dict, r: dict) -> dict:
    """Target minus random: positive = hiding the target changes / loses MORE than a random area of the same size."""
    row = dict(meta)
    row.update({f"dP_target_{k}": v for k, v in est(t["dp_pt"], t["dp_b"]).items()})
    row.update({f"dP_random_{k}": v for k, v in est(r["dp_pt"], r["dp_b"]).items()})
    row.update({f"dP_contrast_{k}": v for k, v in est(t["dp_pt"] - r["dp_pt"], t["dp_b"] - r["dp_b"]).items()})
    if t["loss_b"] is not None and r["loss_b"] is not None:
        row.update({f"auroc_loss_target_{k}": v for k, v in est(t["loss_pt"], t["loss_b"]).items()})
        row.update({f"auroc_loss_random_{k}": v for k, v in est(r["loss_pt"], r["loss_b"]).items()})
        row.update({f"auroc_loss_contrast_{k}": v for k, v in est(t["loss_pt"] - r["loss_pt"], t["loss_b"] - r["loss_b"]).items()})
    else:
        for k in ("target", "random", "contrast"):
            row.update({f"auroc_loss_{k}_est": np.nan, f"auroc_loss_{k}_lo": np.nan, f"auroc_loss_{k}_hi": np.nan})
    return row


# ------------------------------------------------------------------ 1. target versus random (+ view-standardised)
def target_vs_random_table(model, rows, store, W, cols, fill="black", baseline_key=None, min_per_class=20,
                           pos_subset=None) -> pd.DataFrame:
    pos = rows["pos"].to_numpy()
    base3 = store.get(baseline_key, pos) if fill == "black" or baseline_key is not None else None
    out = []
    subs = _subsets(rows)
    for f in FINDINGS:
        col, y_all = cols[f], rows[f].astype(bool).to_numpy()
        tgt = scores(store, pos, fill, "target_masked", f, col)
        rnd = scores(store, pos, fill, "random_area_matched", f, col)
        if not tgt or not rnd:
            continue
        base = base3[:, col]
        for name, sel in subs.items():
            bp = base_auc(y_all[sel], base[sel], W[:, sel], min_per_class=min_per_class)
            t = _effect(y_all[sel], base[sel], [m[sel] for m in tgt], W[:, sel], min_per_class=min_per_class, base_pre=bp)
            r = _effect(y_all[sel], base[sel], [m[sel] for m in rnd], W[:, sel], min_per_class=min_per_class, base_pre=bp)
            out.append(_contrast_row(dict(model=model, finding=f, fill=fill, view_subset=name, n_images=int(sel.sum()),
                                          n_pos=int(y_all[sel].sum()), n_random_placements=len(rnd)), t, r))
        view = rows["view"].to_numpy()
        bp = base_auc(y_all, base, W, view, True, min_per_class)
        t = _effect(y_all, base, tgt, W, view=view, standardised=True, min_per_class=min_per_class, base_pre=bp)
        r = _effect(y_all, base, rnd, W, view=view, standardised=True, min_per_class=min_per_class, base_pre=bp)
        out.append(_contrast_row(dict(model=model, finding=f, fill=fill, view_subset="view_standardised",
                                      n_images=len(y_all), n_pos=int(y_all.sum()), n_random_placements=len(rnd)), t, r))
    return pd.DataFrame(out)


# ------------------------------------------------------------------ 2. standardised masking effects
def standardised_masking_table(model, rows, store, W, cols, baseline_key=None, min_per_class=20) -> pd.DataFrame:
    """Masking effects on the view-standardised AUROC (compares only images of the same view)."""
    pos = rows["pos"].to_numpy()
    base3 = store.get(baseline_key, pos)
    view = rows["view"].to_numpy()
    out = []
    for f in FINDINGS:
        col, y = cols[f], rows[f].astype(bool).to_numpy()
        base = base3[:, col]
        conds = {c: scores(store, pos, "black", c, f, col) for c in ANATOMICAL + ["random_area_matched"]}
        for c in NON_ANATOMICAL:
            conds[c] = scores(store, pos, "black", c, "", col)
            conds[f"area_control_{c}"] = scores(store, pos, "black", f"area_control_{c}", "", col)
        bp = base_auc(y, base, W, view, True, min_per_class)
        for c, lst in conds.items():
            if not lst:
                continue
            e = _effect(y, base, lst, W, view=view, standardised=True, min_per_class=min_per_class, base_pre=bp)
            out.append(dict(model=model, finding=f, condition=c, n_placements=len(lst), n_pos=int(y.sum()),
                            auroc_base_standardised=e["base_pt"],
                            **{f"mean_abs_dP_{k}": v for k, v in est(e["dp_pt"], e["dp_b"]).items()},
                            **({f"auroc_loss_standardised_{k}": v for k, v in est(e["loss_pt"], e["loss_b"]).items()}
                               if e["loss_b"] is not None else
                               dict(auroc_loss_standardised_est=np.nan, auroc_loss_standardised_lo=np.nan,
                                    auroc_loss_standardised_hi=np.nan))))
    return pd.DataFrame(out)


# ------------------------------------------------------------------ 3. fill robustness
def fill_robustness_tables(model, rows, store, W, cols, fills_pos, fills=("black", "mean_grey", "blur"),
                           baseline_key=None, min_per_class=20):
    """Anatomical conditions under each fill, on the images that have all fills. 'black' here is the SAME subset."""
    keep = np.isin(rows["pos"].to_numpy(), fills_pos)
    sub = rows[keep].reset_index(drop=True)
    Wsub = W[:, keep]
    pos = sub["pos"].to_numpy()
    base3 = store.get(baseline_key, pos)
    eff, con = [], []
    for f in FINDINGS:
        col, y = cols[f], sub[f].astype(bool).to_numpy()
        base = base3[:, col]
        bp = base_auc(y, base, Wsub, min_per_class=min_per_class)
        for fill in fills:
            lists = {c: scores(store, pos, fill, c, f, col) for c in ANATOMICAL + ["random_area_matched"]}
            if not all(lists.values()):
                continue
            res = {c: _effect(y, base, lst, Wsub, min_per_class=min_per_class, base_pre=bp) for c, lst in lists.items()}
            for c, e in res.items():
                eff.append(dict(model=model, finding=f, fill=fill, condition=c, n_images=len(sub), n_pos=int(y.sum()),
                                **{f"mean_abs_dP_{k}": v for k, v in est(e["dp_pt"], e["dp_b"]).items()},
                                **({f"auroc_loss_{k}": v for k, v in est(e["loss_pt"], e["loss_b"]).items()}
                                   if e["loss_b"] is not None else
                                   dict(auroc_loss_est=np.nan, auroc_loss_lo=np.nan, auroc_loss_hi=np.nan))))
            con.append(_contrast_row(dict(model=model, finding=f, fill=fill, n_images=len(sub), n_pos=int(y.sum())),
                                     res["target_masked"], res["random_area_matched"]))
    effects, contrasts = pd.DataFrame(eff), pd.DataFrame(con)
    return effects, contrasts, fill_agreement(contrasts)


def fill_agreement(contrasts: pd.DataFrame) -> pd.DataFrame:
    """Does each alternative fill give the same target-minus-random conclusion as black fill (same images)?"""
    out = []
    for (m, f), g in contrasts.groupby(["model", "finding"]):
        g = g.set_index("fill")
        if "black" not in g.index:
            continue
        b = g.loc["black"]
        for fill in g.index:
            if fill == "black":
                continue
            a = g.loc[fill]
            row = dict(model=m, finding=f, fill=fill)
            for key, label in (("dP_contrast", "probability"), ("auroc_loss_contrast", "auroc")):
                be, ae = b[f"{key}_est"], a[f"{key}_est"]
                row[f"{label}_contrast_black"], row[f"{label}_contrast_fill"] = be, ae
                row[f"{label}_same_direction"] = bool(np.sign(be) == np.sign(ae)) if be == be and ae == ae else np.nan
                excl = lambda r: (r[f"{key}_lo"] > 0) or (r[f"{key}_hi"] < 0)           # noqa: E731
                row[f"{label}_same_conclusion"] = bool(
                    (excl(b) == excl(a)) and (np.sign(be) == np.sign(ae))) if be == be and ae == ae else np.nan
            out.append(row)
    return pd.DataFrame(out)


# ------------------------------------------------------------------ 4. retained discrimination
def retained_discrimination_table(model, rows, store, W, cols, baseline_key=None, min_per_class=20) -> pd.DataFrame:
    """(AUROC_masked - 0.5) / (AUROC_base - 0.5). 1 = nothing lost, 0 = back to chance, < 0 = worse than chance."""
    pos = rows["pos"].to_numpy()
    base3 = store.get(baseline_key, pos)
    out = []
    for name, sel in _subsets(rows).items():
        for f in FINDINGS:
            col, y = cols[f], rows[f].astype(bool).to_numpy()[sel]
            if y.sum() < min_per_class or (~y).sum() < min_per_class:
                continue
            Wv, base = W[:, sel], base3[sel, col]
            b_b, b_pt = auc_boots(y, base, Wv), auc_point(y, base)
            conds = {c: scores(store, pos, "black", c, f, col) for c in ANATOMICAL + ["random_area_matched"]}
            for c in NON_ANATOMICAL:
                conds[c] = scores(store, pos, "black", c, "", col)
                conds[f"area_control_{c}"] = scores(store, pos, "black", f"area_control_{c}", "", col)
            for c, lst in conds.items():
                if not lst:
                    continue
                lst = [m[sel] for m in lst]
                m_b = np.mean([auc_boots(y, m, Wv) for m in lst], axis=0)
                m_pt = float(np.mean([auc_point(y, m) for m in lst]))
                with np.errstate(divide="ignore", invalid="ignore"):
                    ratio_b = np.where(np.abs(b_b - 0.5) > 1e-9, (m_b - 0.5) / (b_b - 0.5), np.nan)
                    ratio_pt = (m_pt - 0.5) / (b_pt - 0.5) if abs(b_pt - 0.5) > 1e-9 else np.nan
                out.append(dict(model=model, finding=f, view_subset=name, condition=c, n_pos=int(y.sum()),
                                auroc_base=b_pt, auroc_masked=m_pt, headroom=b_pt - 0.5,
                                reliable=bool(b_pt - 0.5 >= HEADROOM_MIN),
                                **{f"retained_{k}": v for k, v in est(ratio_pt, ratio_b).items()}))
    return pd.DataFrame(out)


# ------------------------------------------------------------------ 5. Grad-CAM versus masking
def weighted_spearman_boots(x, y, W) -> tuple:
    """Spearman correlation and its bootstrap replicates: ranks are taken once, then weighted Pearson on the ranks."""
    rx, ry = sps.rankdata(x), sps.rankdata(y)
    if np.ptp(rx) == 0 or np.ptp(ry) == 0:                 # a constant input has no correlation
        return float("nan"), np.full(W.shape[0], np.nan)
    sw = W.sum(axis=1).astype(np.float64)
    Wd = np.asarray(W, dtype=np.float64)
    mx, my = (Wd @ rx) / sw, (Wd @ ry) / sw
    cov = (Wd @ (rx * ry)) / sw - mx * my
    vx = (Wd @ (rx * rx)) / sw - mx ** 2
    vy = (Wd @ (ry * ry)) / sw - my ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        boots = cov / np.sqrt(vx * vy)
    point = float(np.corrcoef(rx, ry)[0, 1]) if len(x) > 2 else np.nan
    return point, boots


def gradcam_masking_table(model, rows, store, W, cols, per_image: pd.DataFrame, baseline_key=None,
                          min_n=50) -> pd.DataFrame:
    """Per image on POSITIVE images: Grad-CAM enrichment vs the score drop when that same region is hidden.

    target: E_target vs (baseline - target_masked score).   outside: E_outside vs (baseline - nonanatomical score).
    A positive correlation means images whose map is concentrated on the region lose more when it is hidden.
    """
    pos = rows["pos"].to_numpy()
    base3 = store.get(baseline_key, pos)
    g = per_image[per_image["model"] == model]
    out = []
    for f in FINDINGS:
        col = cols[f]
        gf = g[g["finding"] == f].drop_duplicates("pos").set_index("pos")
        y = rows[f].astype(bool).to_numpy()
        base = base3[:, col]
        for region, cond, fkey, enr in (("target", "target_masked", f, "E_target"),
                                        ("outside the thorax", "nonanatomical", "", "E_outside")):
            lst = scores(store, pos, "black", cond, fkey, col)
            if not lst:
                continue
            drop = base - lst[0]
            e = gf.reindex(pos)[enr].to_numpy()
            ok = y & ~np.isnan(e) & ~gf.reindex(pos)["cam_zero"].fillna(True).to_numpy(dtype=bool)
            if ok.sum() < min_n:
                continue
            point, b = weighted_spearman_boots(e[ok], drop[ok], W[:, ok])
            out.append(dict(model=model, finding=f, region=region, enrichment=enr, n_positive_images=int(ok.sum()),
                            **{f"spearman_{k}": v for k, v in est(point, b).items()}))
    return pd.DataFrame(out)
