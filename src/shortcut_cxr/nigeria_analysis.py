"""Label-free analysis of the Nigerian images (Step 10c; Sections 3.8, 3.9, 3.11 and 3.12).

Without labels there is no AUROC, no delta-AUROC, no sensitivity/specificity and no calibration. What remains is
everything that only needs the model outputs and the images:

  * how often each model flags a finding at the FIXED NIH thresholds, compared with the NIH test set,
  * how the three models agree with each other,
  * the change in probability (dP) and in the thresholded call (flip) under every masking condition,
    tested against zero and against the area-matched random controls (Holm-adjusted, Section 3.11),
  * the probability arm of the shortcut decision rule (the AUROC arm cannot be evaluated),
  * Grad-CAM attention inside the target region and outside the thorax,
  * the same quantities for NIH, so the two populations can be put side by side.

Cluster (patient) resampling is used throughout; when no patient ID exists every image is its own cluster.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps

from .conditions import FINDINGS, GENERAL_CONDITIONS
from .experiments import BASELINE_KEY, TARGET_COLS
from .masking_metrics import mean_boots, no_finding_predictions
from .masking_summary import ScoreStore
from .metrics import patient_weights
from .nigeria import cluster_boot, cohens_kappa, nih_flag_rate, spearman_ci, wilson_ci
from .stats import holm_adjust, mannwhitney_independent, shortcut_decision, wilcoxon_paired

COL = {name: i for i, name in enumerate(TARGET_COLS)}
FINDING_CONDS = ["target_masked", "target_only", "cross_masked"]
FAMILY_B, FAMILY_D = FINDING_CONDS, list(GENERAL_CONDITIONS)
FILLS = ["black", "mean_grey", "blur"]
MEASURES = ["A_inside", "E_target", "A_outside", "E_outside"]
P_FLOOR = 1e-300


# ---------------------------------------------------------------- loading
def load_store(masking_dir, model: str) -> ScoreStore:
    from pathlib import Path
    masking_dir = Path(masking_dir)
    store = ScoreStore()
    for phase in ("main", "fills", "controls"):
        f = masking_dir / f"{phase}_{model}.npz"
        if f.exists():
            with np.load(f) as z:
                store.add_phase(z["pos"], z["scores"],
                                pd.read_csv(masking_dir / f"passes_{phase}.csv", keep_default_na=False))
    return store


# ---------------------------------------------------------------- per-image probability changes
def per_image_changes(stores: dict, rows: pd.DataFrame, thresholds: dict) -> pd.DataFrame:
    """Long table: one row per model x finding x condition x fill x image.

    dp_signed = masked - baseline probability (averaged over random placements where a condition has several),
    dp_abs    = |dp| (averaged over placements), flip = share of placements in which the call at the fixed
                threshold changed (0 or 1 when there is one placement).
    """
    pos, pat = rows["pos"].to_numpy(), rows["patient_id"].to_numpy()
    frames = []
    for model, store in stores.items():
        base3 = store.get(BASELINE_KEY, pos)
        keys = sorted({k[:3] for k in store.items if k != BASELINE_KEY})
        for finding in TARGET_COLS:
            col, thr = COL[finding], thresholds[model][finding]
            base = base3[:, col]
            for fill, cond, fkey in keys:
                if fkey not in ("", finding):
                    continue
                places = store.placements(fill, cond, fkey)
                masked = [store.get((fill, cond, fkey, p), pos)[:, col] for p in places]
                d = [m - base for m in masked]
                frames.append(pd.DataFrame({
                    "model": model, "finding": finding, "condition": cond, "fill": fill, "pos": pos,
                    "image_id": rows["image_id"].to_numpy(), "patient_id": pat, "n_placements": len(places),
                    "base": base, "dp_signed": np.mean(d, axis=0), "dp_abs": np.mean([np.abs(x) for x in d], axis=0),
                    "flip": np.mean([(base >= thr) != (m >= thr) for m in masked], axis=0)}))
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------- baseline
def baseline_table(preds: dict, thresholds: dict, nih_metrics: pd.DataFrame | None, nih_nf: pd.DataFrame | None,
                   use_pos=None) -> pd.DataFrame:
    """Score distribution and share flagged at the fixed NIH threshold, next to the NIH test set."""
    rows = []
    nih_name = {f: ("cardiomegaly_all_views" if f == "cardiomegaly" else f) for f in TARGET_COLS}
    for model, df in preds.items():
        sub = df if use_pos is None else df.iloc[use_pos]
        for f in TARGET_COLS:
            s = sub[f].to_numpy()
            k, n = int((s >= thresholds[model][f]).sum()), len(s)
            lo, hi = wilson_ci(k, n)
            row = dict(model=model, target=f, n_images=n, score_mean=s.mean(), score_median=np.median(s),
                       score_q25=np.percentile(s, 25), score_q75=np.percentile(s, 75),
                       threshold=thresholds[model][f], n_flagged=k, flag_rate=k / n, flag_lo=lo, flag_hi=hi,
                       nih_flag_rate=np.nan, nih_score_mean=np.nan, p_vs_nih_exact=np.nan)
            if nih_metrics is not None:
                m = nih_metrics[(nih_metrics["subset"] == "pass") & (nih_metrics["model"] == model)
                                & (nih_metrics["finding"] == nih_name[f])]
                if len(m) == 1:
                    r = m.iloc[0]
                    row["nih_flag_rate"] = nih_flag_rate(r["sens"], r["spec"], r["prevalence"])
                    row["nih_score_mean"] = r["mean_score"]
                    row["p_vs_nih_exact"] = sps.binomtest(k, n, row["nih_flag_rate"]).pvalue
            rows.append(row)
        s3 = sub[TARGET_COLS].to_numpy()
        thr3 = [thresholds[model][f] for f in TARGET_COLS]
        nf = no_finding_predictions(s3, thr3)
        k, n = int(nf.sum()), len(nf)
        lo, hi = wilson_ci(k, n)
        row = dict(model=model, target="no_finding (none flagged)", n_images=n, score_mean=np.nan,
                   score_median=np.nan, score_q25=np.nan, score_q75=np.nan, threshold=np.nan, n_flagged=k,
                   flag_rate=k / n, flag_lo=lo, flag_hi=hi, nih_flag_rate=np.nan, nih_score_mean=np.nan,
                   p_vs_nih_exact=np.nan)
        if nih_nf is not None:
            m = nih_nf[(nih_nf["model"] == model) & (nih_nf["condition"] == "baseline")]
            if len(m) == 1:
                row["nih_flag_rate"] = float(m.iloc[0]["predicted_nf_rate"])
                row["p_vs_nih_exact"] = sps.binomtest(k, n, row["nih_flag_rate"]).pvalue
        rows.append(row)
    out = pd.DataFrame(rows)
    out["diff_vs_nih"] = out["flag_rate"] - out["nih_flag_rate"]
    out["p_vs_nih_holm"] = holm_adjust(out["p_vs_nih_exact"].to_numpy())
    return out


def agreement_table(preds: dict, thresholds: dict) -> pd.DataFrame:
    models = list(preds)
    rows = []
    for f in TARGET_COLS:
        for i in range(len(models)):
            for j in range(i + 1, len(models)):
                a, b = preds[models[i]], preds[models[j]]
                rho = sps.spearmanr(a[f], b[f])[0]
                ka = cohens_kappa(a[f] >= thresholds[models[i]][f], b[f] >= thresholds[models[j]][f])
                rows.append(dict(target=f, model_a=models[i], model_b=models[j], spearman_scores=rho, kappa_flags=ka))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- masking summaries
def summarise_changes(chg: pd.DataFrame, nih_summary: pd.DataFrame | None, nih_decision: pd.DataFrame | None,
                      n_boot: int = 2000, seed: int = 42) -> pd.DataFrame:
    """One row per model x finding x condition x fill, with cluster-bootstrap intervals and the NIH value beside it."""
    nih = {}
    if nih_summary is not None:
        s = nih_summary[(nih_summary["sample"].isin(["full_test", "fill_subset"])) & (nih_summary["view_subset"] == "all")]
        for r in s.itertuples():
            if r.sample == "fill_subset" and r.fill == "black":
                continue
            nih[(r.model, r.finding, r.condition, r.fill)] = (r.dp_abs_mean, r.dp_abs_median, r.flip_rate,
                                                              r.dp_signed_mean)
    if nih_decision is not None:
        for r in nih_decision.itertuples():
            nih[(r.model, r.finding, f"area_control_{r.condition}", "black")] = (r.mean_dp_abs_control, np.nan,
                                                                                  np.nan, np.nan)
    out = []
    for (model, finding, cond, fill), g in chg.groupby(["model", "finding", "condition", "fill"], sort=False):
        W = patient_weights(g["patient_id"].to_numpy(), n_boot, seed)
        row = dict(model=model, finding=finding, condition=cond, fill=fill, n_images=len(g),
                   n_placements=int(g["n_placements"].iloc[0]))
        for name, col in (("dp_signed_mean", "dp_signed"), ("dp_abs_mean", "dp_abs"), ("flip_rate", "flip")):
            b = mean_boots(g[col].to_numpy(), W)
            lo, hi = np.percentile(b, [2.5, 97.5])
            row.update({name: float(g[col].mean()), f"{name}_lo": float(lo), f"{name}_hi": float(hi)})
        row.update(dp_signed_median=float(g["dp_signed"].median()), dp_abs_median=float(g["dp_abs"].median()),
                   dp_abs_q25=float(g["dp_abs"].quantile(.25)), dp_abs_q75=float(g["dp_abs"].quantile(.75)))
        ref = nih.get((model, finding, cond, fill))
        row.update(nih_dp_abs_mean=np.nan, nih_dp_abs_median=np.nan, nih_flip_rate=np.nan, nih_dp_signed_mean=np.nan)
        if ref is not None:
            row.update(nih_dp_abs_mean=ref[0], nih_dp_abs_median=ref[1], nih_flip_rate=ref[2], nih_dp_signed_mean=ref[3])
        row["nih_dp_abs_inside_ci"] = bool(row["dp_abs_mean_lo"] <= row["nih_dp_abs_mean"] <= row["dp_abs_mean_hi"]) \
            if row["nih_dp_abs_mean"] == row["nih_dp_abs_mean"] else np.nan
        out.append(row)
    return pd.DataFrame(out)


def nf_table(stores: dict, rows: pd.DataFrame, thresholds: dict, nih_nf: pd.DataFrame | None,
             n_boot: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Derived No Finding (all three targets below their thresholds): predicted rate and flip rate per condition."""
    pos, pat = rows["pos"].to_numpy(), rows["patient_id"].to_numpy()
    W = patient_weights(pat, n_boot, seed)
    out = []
    for model, store in stores.items():
        thr = np.array([thresholds[model][f] for f in TARGET_COLS])
        base = no_finding_predictions(store.get(BASELINE_KEY, pos), thr)
        for cond in ["baseline"] + FAMILY_D:
            if cond == "baseline":
                nf = base
            else:
                nf = no_finding_predictions(np.stack([store.get(("black", cond, "", 0), pos)[:, COL[f]]
                                                      for f in TARGET_COLS], axis=1), thr)
            flip = (nf != base).astype(float)
            fb = mean_boots(flip, W)
            row = dict(model=model, condition=cond, n_images=len(pos), predicted_nf_rate=float(nf.mean()),
                       flip_rate=float(flip.mean()), flip_lo=float(np.percentile(fb, 2.5)),
                       flip_hi=float(np.percentile(fb, 97.5)), nih_predicted_nf_rate=np.nan, nih_flip_rate=np.nan)
            if nih_nf is not None:
                m = nih_nf[(nih_nf["model"] == model) & (nih_nf["condition"] == cond)]
                if len(m) == 1:
                    row["nih_predicted_nf_rate"] = float(m.iloc[0]["predicted_nf_rate"])
                    row["nih_flip_rate"] = float(m.iloc[0]["flip_rate"])
            out.append(row)
    return pd.DataFrame(out)


# ---------------------------------------------------------------- hypothesis tests and the decision rule
def contrast_tests(chg: pd.DataFrame, e_outside: dict | None = None, alpha: float = 0.05, dp_min: float = 0.10,
                   nih_decision: pd.DataFrame | None = None):
    """Families B, D, S and N on the black-fill passes; returns (paired tests, decision table).

    B: finding-specific conditions, signed dP against zero (Wilcoxon on patient means).
    D: general (non-anatomical) conditions, signed dP against zero.
    S: |dP| of target_masked minus |dP| of the random area-matched mask.
    N: |dP| of each general condition minus |dP| of its area-matched random control.
    Holm within each family. The AUROC arm of Section 3.11 needs labels and is not evaluated.
    """
    blk = chg[chg["fill"] == "black"]
    idx = blk.set_index(["model", "finding", "condition"]).sort_index()
    res = []
    for (model, finding), _ in blk.groupby(["model", "finding"]):
        def get(cond):
            return idx.loc[(model, finding, cond)].sort_values("pos") if (model, finding, cond) in idx.index else None
        for fam, conds in (("B", FAMILY_B), ("D", FAMILY_D)):
            for c in conds:
                g = get(c)
                if g is None:
                    continue
                w = wilcoxon_paired(g["dp_signed"].to_numpy(), g["patient_id"].to_numpy())
                res.append(dict(model=model, finding=finding, condition=c, family=fam, n_images=len(g),
                                median_dp_signed=float(g["dp_signed"].median()),
                                median_dp_abs=float(g["dp_abs"].median()), mean_dp_abs=float(g["dp_abs"].mean()),
                                n_patients=w["n_patients"], rank_biserial=w["rank_biserial"], p_raw=w["p"]))
        t, r = get("target_masked"), get("random_area_matched")
        if t is not None and r is not None:
            d = t["dp_abs"].to_numpy() - r["dp_abs"].to_numpy()
            w = wilcoxon_paired(d, t["patient_id"].to_numpy())
            res.append(dict(model=model, finding=finding, condition="target_masked_minus_random", family="S",
                            n_images=len(t), median_dp_abs=float(np.median(d)), mean_dp_abs=float(d.mean()),
                            n_patients=w["n_patients"], rank_biserial=w["rank_biserial"], p_raw=w["p"]))
        for c in FAMILY_D:
            g, ctl = get(c), get(f"area_control_{c}")
            if g is None or ctl is None:
                continue
            d = g["dp_abs"].to_numpy() - ctl["dp_abs"].to_numpy()
            w = wilcoxon_paired(d, g["patient_id"].to_numpy())
            res.append(dict(model=model, finding=finding, condition=f"{c}_vs_area_control", base_condition=c,
                            family="N", n_images=len(g), mean_dp_abs_cond=float(g["dp_abs"].mean()),
                            mean_dp_abs_control=float(ctl["dp_abs"].mean()), median_dp_abs=float(np.median(d)),
                            mean_dp_abs=float(d.mean()), n_patients=w["n_patients"], rank_biserial=w["rank_biserial"],
                            p_raw=w["p"]))
    res = pd.DataFrame(res)
    res["p_holm"] = np.nan
    for fam in res["family"].unique():
        m = res["family"] == fam
        res.loc[m, "p_holm"] = holm_adjust(res.loc[m, "p_raw"].to_numpy())
    res["p_raw"] = res["p_raw"].clip(lower=P_FLOOR)
    res["p_holm"] = res["p_holm"].clip(lower=P_FLOOR)
    res["significant"] = res["p_holm"] < alpha

    dec = []
    ctrl = res[res["family"] == "N"].set_index(["model", "finding", "base_condition"]) if (res["family"] == "N").any() else None
    nih_dec = None
    if nih_decision is not None:
        nih_dec = nih_decision.set_index(["model", "finding", "condition"])
    for r in res[res["family"] == "D"].itertuples(index=False):
        key = (r.model, r.finding, r.condition)
        c = ctrl.loc[key] if ctrl is not None and key in ctrl.index else None
        beats = None if c is None else bool(c["p_holm"] < alpha and c["mean_dp_abs"] > 0)
        d = shortcut_decision(r.p_holm, np.nan, r.median_dp_abs, np.nan, (e_outside or {}).get((r.model, r.finding)),
                              alpha, dp_min, 0.05, beats, None)
        row = dict(model=r.model, finding=r.finding, condition=r.condition, median_dp_abs=r.median_dp_abs,
                   p_dp_holm=r.p_holm, mean_dp_abs_condition=(c["mean_dp_abs_cond"] if c is not None else np.nan),
                   mean_dp_abs_control=(c["mean_dp_abs_control"] if c is not None else np.nan),
                   p_dp_holm_vs_control=(c["p_holm"] if c is not None else np.nan), exceeds_control_dp=beats,
                   median_E_outside_flagged=(e_outside or {}).get((r.model, r.finding), np.nan),
                   probability_arm_flag=d["flag_by_dp"], flagged_probability_arm_only=d["flagged"],
                   decision_probability_arm_only=d["decision"])
        if nih_dec is not None and key in nih_dec.index:
            n = nih_dec.loc[key]
            row.update(nih_flag_by_dp=bool(n["flag_by_dp"]), nih_flagged_final=bool(n["flagged"]),
                       same_probability_arm_as_nih=bool(n["flag_by_dp"]) == bool(d["flag_by_dp"]))
        dec.append(row)
    return res, pd.DataFrame(dec)


def fill_agreement(chg: pd.DataFrame, rows_cols=("model", "finding", "condition")) -> pd.DataFrame:
    """Does the effect of a mask depend on the fill? Per-image dP under mean_grey / blur against black."""
    out = []
    sub = chg[chg["condition"].isin(FAMILY_B + ["random_area_matched"])]
    for (model, finding, cond), g in sub.groupby(list(rows_cols), sort=False):
        piv = g.pivot_table(index="pos", columns="fill", values="dp_signed")
        if "black" not in piv:
            continue
        for fill in ("mean_grey", "blur"):
            if fill not in piv:
                continue
            ok = piv[["black", fill]].dropna()
            rho = sps.spearmanr(ok["black"], ok[fill])[0] if len(ok) > 4 and ok.std().min() > 0 else np.nan
            ab = g.groupby("fill")["dp_abs"].mean()
            out.append(dict(model=model, finding=finding, condition=cond, fill=fill, n_images=len(ok),
                            spearman_dp_vs_black=rho, dp_abs_mean_black=ab.get("black", np.nan),
                            dp_abs_mean_fill=ab.get(fill, np.nan),
                            same_direction=bool(np.sign(ok["black"].mean()) == np.sign(ok[fill].mean()))))
    return pd.DataFrame(out)


# ---------------------------------------------------------------- Grad-CAM
def gradcam_tables(g_nig: pd.DataFrame, g_nih: pd.DataFrame | None, nih_summary: pd.DataFrame | None,
                   n_boot: int = 1000, seed: int = 42):
    """(Nigerian summary, NIH-vs-Nigeria comparison).

    Nigerian summary: all images and model-flagged images (a flag is a prediction, not a diagnosis).
    Comparison: Mann-Whitney U on patient means, NIH test images (all) against Nigerian images (all), Holm-adjusted.
    """
    g = g_nig[~g_nig["cam_zero"].astype(bool)]
    summ = []
    for (model, finding), d in g.groupby(["model", "finding"], sort=False):
        for sample, part in (("all images", d), ("model-flagged", d[d["flagged"] == 1]),
                             ("not flagged", d[d["flagged"] == 0])):
            if len(part) < 2:
                continue
            row = dict(model=model, finding=finding, sample=sample, n_images=len(part),
                       target_area_mean=float(part["target_area"].mean()))
            W = patient_weights(part["patient_id"].to_numpy(), n_boot, seed)
            for m in MEASURES:
                v = part[m].to_numpy(float)
                ok = ~np.isnan(v)
                if ok.sum() < 2:
                    continue
                b = mean_boots(v[ok], W[:, ok])
                row.update({f"{m}_mean": float(v[ok].mean()), f"{m}_mean_lo": float(np.percentile(b, 2.5)),
                            f"{m}_mean_hi": float(np.percentile(b, 97.5)), f"{m}_median": float(np.median(v[ok]))})
                if m.startswith("E_"):
                    row[f"share_{m}_gt1"] = float((v[ok] > 1).mean())
            summ.append(row)
    summ = pd.DataFrame(summ)
    comp = []
    if g_nih is not None:
        n = g_nih[~g_nih["cam_zero"].astype(bool)]
        for (model, finding), d in g.groupby(["model", "finding"], sort=False):
            ref = n[(n["model"] == model) & (n["finding"] == finding)]
            for m in MEASURES:
                a, b = d[m].to_numpy(float), ref[m].to_numpy(float)
                ka, kb = ~np.isnan(a), ~np.isnan(b)
                if ka.sum() < 5 or kb.sum() < 5:
                    continue
                t = mannwhitney_independent(a[ka], d["patient_id"].to_numpy()[ka], b[kb],
                                            ref["patient_id"].to_numpy()[kb])
                comp.append(dict(model=model, finding=finding, measure=m, n_nigeria=t["n1"], n_nih=t["n2"],
                                 median_nigeria=t["median1"], median_nih=t["median2"], U=t["U"], p_raw=t["p"],
                                 prob_superiority=t["prob_superiority"], rank_biserial=t["rank_biserial"]))
    comp = pd.DataFrame(comp)
    if len(comp):
        comp["p_holm"] = holm_adjust(comp["p_raw"].to_numpy())
        comp["significant"] = comp["p_holm"] < 0.05
    return summ, comp


def gradcam_masking_link(g_nig: pd.DataFrame, chg: pd.DataFrame, n_boot: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Per image: does more attention inside the target (outside the thorax) go with a bigger dP when it is hidden?"""
    out = []
    blk = chg[chg["fill"] == "black"]
    for (model, finding), d in g_nig.groupby(["model", "finding"], sort=False):
        for measure, cond in (("E_target", "target_masked"), ("E_outside", "nonanatomical")):
            c = blk[(blk["model"] == model) & (blk["finding"] == finding) & (blk["condition"] == cond)]
            m = d.merge(c[["pos", "dp_abs"]], on="pos")
            est, lo, hi, n = spearman_ci(m[measure], m["dp_abs"], m["patient_id"], n_boot, seed)
            out.append(dict(model=model, finding=finding, enrichment=measure, condition=cond, n_images=n,
                            spearman=est, lo=lo, hi=hi))
    return pd.DataFrame(out)


# ---------------------------------------------------------------- optional exact comparison of dP with NIH
def exact_dp_comparison(nih_masking_dir, nig_chg: pd.DataFrame, nih_thresholds_models: list) -> pd.DataFrame:
    """Mann-Whitney on patient-mean |dP|, NIH test images against Nigerian images (needs the NIH masking folder)."""
    from pathlib import Path
    d = Path(nih_masking_dir)
    rows = pd.read_csv(d / "rows.csv")
    pos, pat = rows["pos"].to_numpy(), rows["patient_id"].to_numpy()
    out = []
    for model in nih_thresholds_models:
        store = load_store(d, model)
        base3 = store.get(BASELINE_KEY, pos)
        for finding in TARGET_COLS:
            for cond in FINDING_CONDS + FAMILY_D:
                fkey = finding if cond in FINDING_CONDS else ""
                if not store.has(("black", cond, fkey, 0)):
                    continue
                nih_dp = np.abs(store.get(("black", cond, fkey, 0), pos)[:, COL[finding]] - base3[:, COL[finding]])
                nig = nig_chg[(nig_chg["model"] == model) & (nig_chg["finding"] == finding)
                              & (nig_chg["condition"] == cond) & (nig_chg["fill"] == "black")]
                if len(nig) < 5:
                    continue
                t = mannwhitney_independent(nig["dp_abs"].to_numpy(), nig["patient_id"].to_numpy(), nih_dp, pat)
                out.append(dict(model=model, finding=finding, condition=cond, n_nigeria=t["n1"], n_nih=t["n2"],
                                median_abs_dp_nigeria=t["median1"], median_abs_dp_nih=t["median2"],
                                prob_superiority=t["prob_superiority"], rank_biserial=t["rank_biserial"], p_raw=t["p"]))
    out = pd.DataFrame(out)
    if len(out):
        out["p_holm"] = holm_adjust(out["p_raw"].to_numpy())
        out["significant"] = out["p_holm"] < 0.05
    return out


NOT_TESTABLE = pd.DataFrame([
    ("AUROC and its bootstrap interval, NIH versus Nigeria comparison of discrimination",
     "needs a reference label for each image"),
    ("Sensitivity and specificity at the fixed thresholds", "needs a reference label"),
    ("Calibration (expected calibration error, Brier score)", "needs a reference label"),
    ("Delta-AUROC under masking and the AUROC arm of the decision rule (Section 3.11)", "needs a reference label"),
    ("Grad-CAM attention in truly positive versus truly negative images", "needs a reference label; model-flagged "
     "images are used instead and are not the same thing"),
    ("PA versus AP analysis", "only possible for images whose DICOM ViewPosition tag is filled in"),
], columns=["analysis", "why_it_cannot_be_done"])
