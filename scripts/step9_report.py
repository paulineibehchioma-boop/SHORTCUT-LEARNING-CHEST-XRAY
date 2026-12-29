"""Step 9: every Chapter Four table and figure, rebuilt from the saved results with one command.

Usage:
    python scripts/step9_report.py
    python scripts/step9_report.py --work-dir /kaggle/working

Reads  <work>/results/*.csv (Steps 3 to 8), <work>/masking/rows.csv, <work>/tables, <work>/predictions
Writes <work>/report/tables/*.csv, report/chapter4_tables.xlsx, report/tables.md,
       report/figures/*.png, report/manifest.json
A table or figure whose source file is missing is skipped and listed at the end; nothing is computed here
that is not already in a saved file (apart from reliability curves, which are drawn from the saved baseline scores).
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from shortcut_cxr.config import load_config  # noqa: E402

MODELS = ["chex", "pc", "mimic_ch"]
from shortcut_cxr.findings import FINDINGS, PRETTY, grid  # noqa: E402
ANATOMICAL = ["target_masked", "target_only", "cross_masked", "random_area_matched"]
NON_ANATOMICAL = ["border", "corners", "marker_text", "nonanatomical"]


def panels(width, height, **kw):
    """One panel per finding (two rows of three for six findings). Returns (fig, flat array of axes)."""
    rows, cols = grid()
    fig, axes = plt.subplots(rows, cols, figsize=(width, height * rows), **kw)
    axes = np.atleast_1d(axes).ravel()
    for extra in axes[len(FINDINGS):]:
        extra.axis("off")
    return fig, axes[:len(FINDINGS)]

COLORS = {"chex": "#1f77b4", "pc": "#d62728", "mimic_ch": "#2ca02c"}


class Report:
    def __init__(self, work: Path):
        self.work, self.res = work, work / "results"
        self.tdir, self.fdir = work / "report" / "tables", work / "report" / "figures"
        self.tdir.mkdir(parents=True, exist_ok=True)
        self.fdir.mkdir(parents=True, exist_ok=True)
        self.tables, self.figures, self.skipped, self.sources = {}, [], [], set()

    def read(self, rel, **kw):
        p = self.work / rel
        if not p.exists():
            return None
        self.sources.add(p)
        return pd.read_csv(p, **kw)

    def table(self, name, df, why_missing=None):
        if df is None or len(df) == 0:
            self.skipped.append(f"table {name}: {why_missing or 'no data'}")
            return
        df.to_csv(self.tdir / f"{name}.csv", index=False)
        self.tables[name] = df

    def figure(self, name, fn, why_missing=None, **data):
        if any(v is None or len(v) == 0 for v in data.values()):
            self.skipped.append(f"figure {name}: {why_missing or 'no data'}")
            return
        fig = fn(**data)
        if fig is None:
            self.skipped.append(f"figure {name}: {why_missing or 'no data'}")
            return
        fig.savefig(self.fdir / f"{name}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        self.figures.append(name)


def ci(v, lo, hi, signed=False, nd=3):
    f = f"{{:+.{nd}f}}" if signed else f"{{:.{nd}f}}"
    return [f"{f.format(a)} ({f.format(b)}, {f.format(c)})" for a, b, c in zip(v, lo, hi)]


def pval(p):
    """p-values for the tables: <1e-300 (floating-point floor), scientific notation below 0.001, else 3 decimals."""
    return ["" if x != x else ("<1e-300" if x <= 1e-300 else (f"{x:.1e}" if x < 0.001 else f"{x:.3f}")) for x in p]


# ------------------------------------------------------------------ tables
def build_tables(R: Report):
    rows = R.read("masking/rows.csv")
    if rows is not None:
        out = []
        for f in FINDINGS + ["no_finding"]:
            out.append(dict(finding=f, n_images=len(rows), n_patients=rows["patient_id"].nunique(),
                            n_positive=int(rows[f].sum()), prevalence_pct=round(100 * rows[f].mean(), 2),
                            pa_share_pct=round(100 * (rows["view"] == "PA").mean(), 1)))
        R.table("T1_analysed_cohort", pd.DataFrame(out))
    else:
        R.skipped.append("table T1_analysed_cohort: masking/rows.csv missing")

    b = R.read("results/baseline_metrics.csv")
    if b is not None:
        m = b[b["subset"] == "pass"].copy()
        t = pd.DataFrame(dict(finding=m["finding"], model=m["model"], n_pos=m["n_pos"],
                              prevalence_pct=(100 * m["prevalence"]).round(1),
                              AUROC_95CI=ci(m["auroc"], m["auroc_lo"], m["auroc_hi"]),
                              threshold=m["threshold"].round(3),
                              sensitivity_95CI=ci(m["sens"], m["sens_lo"], m["sens_hi"]),
                              specificity_95CI=ci(m["spec"], m["spec_lo"], m["spec_hi"]),
                              ECE=m["ece"].round(3), Brier=m["brier"].round(3)))
        R.table("T2_baseline_performance", t.sort_values(["finding", "model"]))
    else:
        R.skipped.append("table T2_baseline_performance: results/baseline_metrics.csv missing (run Step 3b)")
    t3 = R.read("results/no_finding_binary.csv")
    if t3 is not None:
        if "balanced_accuracy" not in t3:
            t3["balanced_accuracy"] = (t3["sens"] + t3["spec"]) / 2
        if "all_nf_accuracy" not in t3 and "n_images" in t3:
            t3["all_nf_accuracy"] = t3["n_nf"] / t3["n_images"]          # accuracy of calling EVERY image No Finding
        keep3 = ["model", "reference", "n_images", "n_nf", "predicted_nf_rate", "accuracy", "all_nf_accuracy",
                 "balanced_accuracy", "sens", "spec", "precision", "f1"]
        t3 = t3[[c for c in keep3 if c in t3]].round(3)
    R.table("T3_no_finding_binary", t3, "run Step 3b")

    s = R.read("results/masking_summary.csv")
    if s is not None:
        main = s[(s["sample"] == "full_test") & (s["view_subset"] == "all") & (s["fill"] == "black")]
        main = main.assign(dAUROC=ci(main["delta_auroc"], main["delta_auroc_lo"], main["delta_auroc_hi"], True))
        t4 = main.pivot_table(index=["finding", "condition"], columns="model", values="dAUROC", aggfunc="first")
        R.table("T4_delta_auroc_black_fill", t4.reset_index())
        t5 = main.pivot_table(index=["finding", "condition"], columns="model",
                              values=["dp_abs_mean", "dp_signed_mean", "flip_rate"]).round(3)
        t5.columns = [f"{a}_{b}" for a, b in t5.columns]
        R.table("T5_probability_change_black_fill", t5.reset_index())
        fills = s[(s["sample"] == "fill_subset")]
        if len(fills):
            fills = fills.assign(dAUROC=ci(fills["delta_auroc"], fills["delta_auroc_lo"], fills["delta_auroc_hi"], True))
            R.table("T6_fill_robustness", fills.pivot_table(index=["finding", "condition", "model"], columns="fill",
                                                            values="dAUROC", aggfunc="first").reset_index())
        pa = s[(s["view_subset"] == "PA") & (s["sample"] == "full_test")]
        if len(pa):
            R.table("T6b_cardiomegaly_PA_only", pa[["model", "condition", "n_images", "n_pos", "auroc_base", "auroc_masked",
                                                    "delta_auroc", "delta_auroc_lo", "delta_auroc_hi",
                                                    "dp_abs_mean"]].round(3))
    else:
        R.skipped.append("tables T4 to T6: results/masking_summary.csv missing (run Step 6b)")
    # ---- view analysis (Step 8b)
    vb, va, vs = R.read("results/view_baseline.csv"), R.read("results/view_alone.csv"), R.read("results/view_signal_in_scores.csv")
    if vb is not None:
        def cell(r):
            return f"{r.auroc_est:.3f} ({r.auroc_lo:.3f}, {r.auroc_hi:.3f})"
        vb = vb.assign(AUROC_95CI=vb.apply(cell, axis=1))
        t12 = vb.pivot_table(index=["finding", "model"], columns="view_subset", values="AUROC_95CI", aggfunc="first")
        t12 = t12[[c for c in ["all", "PA", "AP", "AP_minus_PA", "view_standardised", "pooled_minus_standardised"] if c in t12]]
        R.table("T12_baseline_auroc_by_view", t12.reset_index())
    else:
        R.skipped.append("table T12_baseline_auroc_by_view: results/view_baseline.csv missing (run Step 8b)")
    if va is not None and vs is not None:
        t13 = vs.merge(va[["finding", "prevalence_PA", "prevalence_AP", "auroc_view_alone", "auroc_view_alone_lo",
                           "auroc_view_alone_hi"]], on="finding")
        R.table("T13_view_as_confounder", t13.round(3))
    else:
        R.skipped.append("table T13_view_as_confounder: run Step 8b")
    for name, rel in (("T14_masking_by_view", "results/view_masking.csv"),
                      ("T15_nonanatomical_vs_control_by_view", "results/view_nonanatomical_excess.csv"),
                      ("T16_gradcam_by_view", "results/view_gradcam.csv")):
        d = R.read(rel)
        if d is not None:
            R.table(name, d.round(3))
        else:
            R.skipped.append(f"table {name}: {rel} missing (run Step 8b)")
    # ---- extra analyses (Step 8c, 5b)
    def ci3(d, k, nd=3):
        return [f"{a:+.{nd}f} ({b:+.{nd}f}, {c:+.{nd}f})" for a, b, c in zip(d[f"{k}_est"], d[f"{k}_lo"], d[f"{k}_hi"])]
    tv = R.read("results/target_vs_random_auroc.csv")
    if tv is not None:
        R.table("T17_target_vs_random_by_view", pd.DataFrame(dict(
            model=tv["model"], finding=tv["finding"], view_subset=tv["view_subset"], n_images=tv["n_images"],
            dP_target_minus_random=ci3(tv, "dP_contrast"), AUROC_loss_target=ci3(tv, "auroc_loss_target"),
            AUROC_loss_random=ci3(tv, "auroc_loss_random"), AUROC_loss_target_minus_random=ci3(tv, "auroc_loss_contrast"))))
    else:
        R.skipped.append("table T17_target_vs_random_by_view: results/target_vs_random_auroc.csv missing (run Step 8c)")
    sd = R.read("results/masking_standardised.csv")
    if sd is not None:
        R.table("T18_masking_view_standardised", pd.DataFrame(dict(
            model=sd["model"], finding=sd["finding"], condition=sd["condition"],
            baseline_AUROC_standardised=sd["auroc_base_standardised"].round(3),
            mean_abs_dP=ci3(sd, "mean_abs_dP"), AUROC_loss_standardised=ci3(sd, "auroc_loss_standardised"))))
    else:
        R.skipped.append("table T18_masking_view_standardised: run Step 8c")
    fc, fa = R.read("results/fill_robustness_contrasts.csv"), R.read("results/fill_robustness_agreement.csv")
    if fc is not None and fa is not None:
        t19 = pd.DataFrame(dict(model=fc["model"], finding=fc["finding"], fill=fc["fill"],
                                dP_target_minus_random=ci3(fc, "dP_contrast"),
                                AUROC_loss_target_minus_random=ci3(fc, "auroc_loss_contrast")))
        t19 = t19.merge(fa[["model", "finding", "fill", "probability_same_conclusion", "auroc_same_conclusion"]],
                        on=["model", "finding", "fill"], how="left")
        R.table("T19_fill_robustness", t19)
    else:
        R.skipped.append("table T19_fill_robustness: run Step 8c (needs the fill-subset results)")
    rd = R.read("results/retained_discrimination.csv")
    if rd is not None:
        R.table("T20_retained_discrimination", pd.DataFrame(dict(
            model=rd["model"], finding=rd["finding"], view_subset=rd["view_subset"], condition=rd["condition"],
            baseline_AUROC=rd["auroc_base"].round(3), reliable_baseline_ge_0_60=rd["reliable"],
            retained=ci3(rd, "retained", 2))))
    else:
        R.skipped.append("table T20_retained_discrimination: run Step 8c")
    gl = R.read("results/gradcam_masking_link.csv")
    if gl is not None:
        R.table("T21_gradcam_vs_masking", pd.DataFrame(dict(
            model=gl["model"], finding=gl["finding"], region=gl["region"], n_positive_images=gl["n_positive_images"],
            spearman_rho=ci3(gl, "spearman"))))
    else:
        R.skipped.append("table T21_gradcam_vs_masking: run Step 8c (needs Step 7 results)")
    cb, cp = R.read("results/ctr_baseline.csv"), R.read("results/ctr_plausibility.csv")
    if cb is not None:
        t22 = cb.assign(AUROC_95CI=[f"{a:.3f} ({b:.3f}, {c:.3f})" for a, b, c in zip(cb.auroc_est, cb.auroc_lo, cb.auroc_hi)],
                        model_minus_CTR=[("" if d != d else f"{d:+.3f} ({l:+.3f}, {h:+.3f})") for d, l, h in
                                         zip(cb.diff_vs_ctr_est, cb.diff_vs_ctr_lo, cb.diff_vs_ctr_hi)])
        R.table("T22_cardiothoracic_ratio_baseline", t22[["score", "view_subset", "n_images", "n_pos", "AUROC_95CI", "model_minus_CTR"]])
        if cp is not None:
            R.table("T22b_ctr_mask_plausibility", cp.round(3))
    else:
        R.skipped.append("table T22_cardiothoracic_ratio_baseline: run Step 5b")
    nf = R.read("results/masking_no_finding.csv")
    if nf is not None:
        nf = nf.assign(balanced_accuracy=(nf["sens"] + nf["spec"]) / 2)
        R.table("T7_no_finding_under_masking", nf[["model", "condition", "n_images", "predicted_nf_rate", "accuracy",
                                                   "balanced_accuracy", "sens", "spec", "flip_rate", "flip_rate_lo", "flip_rate_hi"]].round(3))
    else:
        R.skipped.append("table T7_no_finding_under_masking: results/masking_no_finding.csv missing")
    g = R.read("results/gradcam_summary.csv")
    if g is not None:
        keep = ["model", "finding", "sample", "n_images", "target_area_mean", "A_inside_median", "A_inside_q25",
                "A_inside_q75", "E_target_median", "share_E_target_gt1", "A_outside_median", "E_outside_median",
                "E_outside_q25", "E_outside_q75", "share_E_outside_gt1"]
        R.table("T8_gradcam_summary", g[[c for c in keep if c in g]].round(3))
    else:
        R.skipped.append("table T8_gradcam_summary: results/gradcam_summary.csv missing (run Step 7)")
    st = R.read("results/stats_paired_tests.csv")
    if st is not None:
        m = st[(st["subset"] == "all") & st["family"].isin(["B", "D"])]
        t9 = pd.DataFrame(dict(family=m["family"], model=m["model"], finding=m["finding"], condition=m["condition"],
                               median_abs_dP=m["median_dp_abs"].round(3), p_dP_holm=pval(m["p_dp_holm"]),
                               delta_AUROC=m["delta_auroc"].round(3), p_AUROC_holm=pval(m["p_auc_holm"])))
        R.table("T9_paired_tests_holm", t9)
        nn = st[(st["family"] == "N") & (st["subset"] == "all")]
        if len(nn):
            t11 = pd.DataFrame(dict(model=nn["model"], finding=nn["finding"], condition=nn["base_condition"],
                                    control_placements=nn["n_control_placements"],
                                    mean_abs_dP_condition=nn["mean_dp_abs_cond"].round(3),
                                    mean_abs_dP_control=nn["mean_dp_abs_control"].round(3),
                                    p_dP_holm=pval(nn["p_dp_holm"]),
                                    AUROC_condition=nn["auroc_cond"].round(3), AUROC_control=nn["auroc_control"].round(3),
                                    AUROC_loss_beyond_control=nn["delta_auroc"].round(3),
                                    p_AUROC_holm=pval(nn["p_auc_holm"])))
            R.table("T11_nonanatomical_vs_area_control", t11.sort_values(["finding", "condition", "model"]))
        else:
            R.skipped.append("table T11_nonanatomical_vs_area_control: no control results (run Step 6 phase 'controls', then Step 8)")
        sec = st[st["family"] == "S"]
        cols9b = ["model", "finding", "subset", "mean_dp_abs", "rank_biserial_dp", "p_dp_raw", "p_dp_holm",
                  "auroc_target_masked", "auroc_random_mean", "delta_auroc", "p_auc_raw", "p_auc_holm"]
        R.table("T9b_target_vs_random_control", sec[[c for c in cols9b if c in sec]].round(4))
    else:
        R.skipped.append("tables T9, T9b: results/stats_paired_tests.csv missing (run Step 8)")
    dec = R.read("results/stats_decision_rule.csv")
    if dec is not None:
        cols = ["model", "finding", "condition", "median_dp_abs", "delta_auroc", "p_dp_holm", "p_auc_holm",
                "mean_dp_abs_condition", "mean_dp_abs_control", "p_dp_holm_vs_control", "p_auc_holm_vs_control",
                "flagged_uncontrolled", "flagged", "median_E_outside_positives", "decision"]
        R.table("T10_decision_rule", dec[[c for c in cols if c in dec]].round(4))
    else:
        R.skipped.append("table T10_decision_rule: results/stats_decision_rule.csv missing (run Step 8)")


# ------------------------------------------------------------------ figures
def fig_baseline(b):
    b = b[(b["subset"] == "pass") & b["finding"].isin(list(FINDINGS) + ["cardiomegaly_PA (primary)", "cardiomegaly_all_views"])]
    names = list(dict.fromkeys(b["finding"]))
    fig, ax = plt.subplots(figsize=(7.5, 0.9 * len(names) + 1.8))
    for k, mod in enumerate(MODELS):
        d = b[b["model"] == mod].set_index("finding").reindex(names)
        y = np.arange(len(names)) + (k - 1) * 0.22
        ax.errorbar(d["auroc"], y, xerr=[d["auroc"] - d["auroc_lo"], d["auroc_hi"] - d["auroc"]], fmt="o", ms=5,
                    color=COLORS[mod], capsize=2, label=mod)
    ax.set_yticks(range(len(names)), [n.replace("_", " ") for n in names])
    ax.invert_yaxis()
    ax.axvline(0.5, color="grey", lw=0.8, ls=":")
    ax.set_xlabel("AUROC (95% patient-level bootstrap CI)")
    ax.set_title("Baseline discrimination on the NIH test images")
    ax.legend(frameon=False)
    return fig


def fig_delta_auroc(s):
    s = s[(s["sample"] == "full_test") & (s["view_subset"] == "all") & (s["fill"] == "black")]
    conds = ANATOMICAL + NON_ANATOMICAL
    fig, axes = panels(15, 4.8, sharex=True)
    for ax, f in zip(axes, FINDINGS):
        for k, mod in enumerate(MODELS):
            d = s[(s["finding"] == f) & (s["model"] == mod)].set_index("condition").reindex(conds)
            y = np.arange(len(conds)) + (k - 1) * 0.22
            ax.errorbar(d["delta_auroc"], y, xerr=[d["delta_auroc"] - d["delta_auroc_lo"],
                                                   d["delta_auroc_hi"] - d["delta_auroc"]],
                        fmt="o", ms=4, color=COLORS[mod], capsize=2, label=mod)
        ax.axvline(0, color="black", lw=0.8)
        ax.axhline(len(ANATOMICAL) - 0.5, color="grey", lw=0.6, ls="--")
        ax.set_yticks(range(len(conds)), conds if ax is axes[0] else [])
        ax.invert_yaxis()
        ax.set_title(PRETTY[f])
        ax.set_xlabel("ΔAUROC (baseline − masked)")
    axes[0].legend(frameon=False, loc="lower right")
    fig.suptitle("Loss of AUROC under each masking condition (black fill, 95% paired patient-level CI)")
    return fig


def fig_dp_heatmap(s):
    s = s[(s["sample"] == "full_test") & (s["view_subset"] == "all") & (s["fill"] == "black")]
    conds = ANATOMICAL + NON_ANATOMICAL
    pt = s.pivot_table(index=["model", "finding"], columns="condition", values="dp_abs_mean").reindex(columns=conds)
    fig, ax = plt.subplots(figsize=(10, 0.45 * len(pt) + 2))
    im = ax.imshow(pt.to_numpy(), cmap="viridis", aspect="auto", vmin=0)
    ax.set_xticks(range(len(conds)), conds, rotation=40, ha="right")
    ax.set_yticks(range(len(pt)), [f"{m} · {PRETTY[f]}" for m, f in pt.index])
    for (i, j), v in np.ndenumerate(pt.to_numpy()):
        if v == v:
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v < 0.5 * np.nanmax(pt.to_numpy()) else "black")
    fig.colorbar(im, ax=ax, label="mean |ΔP|")
    ax.set_title("Mean absolute change in the finding's probability")
    return fig


def fig_gradcam(per_image):
    pos = per_image[per_image["label"] == 1]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, col, title in ((axes[0], "E_target", "Enrichment in the target region (E_target)"),
                           (axes[1], "E_outside", "Enrichment outside the thorax (E_outside)")):
        data, labels, colors = [], [], []
        for f in FINDINGS:
            for mod in MODELS:
                v = pos[(pos["finding"] == f) & (pos["model"] == mod)][col].dropna().to_numpy()
                if len(v):
                    data.append(v), labels.append(f"{PRETTY[f].split('/')[0]}\n{mod}"), colors.append(COLORS[mod])
        bp = ax.boxplot(data, showfliers=False, patch_artist=True, tick_labels=labels)
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c), patch.set_alpha(0.5)
        ax.axhline(1, color="black", lw=0.8, ls="--")
        ax.set_title(title)
        ax.tick_params(axis="x", labelsize=6, rotation=60)
    fig.suptitle("Grad-CAM enrichment on positive images (1 = proportional to area)")
    return fig


def fig_controls(st):
    st = st[(st["family"] == "N") & (st["subset"] == "all")]
    if len(st) == 0:
        return None
    conds = NON_ANATOMICAL
    fig, axes = panels(15, 4.6, sharex=True)
    for ax, f in zip(axes, FINDINGS):
        for k, mod in enumerate(MODELS):
            d = st[(st["finding"] == f) & (st["model"] == mod)].set_index("base_condition").reindex(conds)
            y = np.arange(len(conds)) + (k - 1) * 0.22
            ax.scatter(d["mean_dp_abs_cond"], y, color=COLORS[mod], s=36, zorder=3, label=f"{mod}: condition")
            ax.scatter(d["mean_dp_abs_control"], y, facecolors="none", edgecolors=COLORS[mod], s=36, zorder=3,
                       label=f"{mod}: area-matched random mask")
            for yy, a, b in zip(y, d["mean_dp_abs_cond"], d["mean_dp_abs_control"]):
                ax.plot([a, b], [yy, yy], color=COLORS[mod], lw=0.8, alpha=0.6)
        ax.set_yticks(range(len(conds)), conds if ax is axes[0] else [])
        ax.invert_yaxis()
        ax.set_title(PRETTY[f])
        ax.set_xlabel("mean |ΔP|")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle("Non-anatomical masking against a random mask of the same area "
                 "(filled = condition, open = control; condition right of control = specific effect)")
    return fig


def fig_view_auroc(vb):
    d = vb[vb["view_subset"].isin(["PA", "AP"])]
    fig, axes = panels(14, 4.2, sharex=True)
    for ax, f in zip(axes, FINDINGS):
        for k, mod in enumerate(MODELS):
            for j, (v, mk) in enumerate((("PA", "o"), ("AP", "s"))):
                r = d[(d["finding"] == f) & (d["model"] == mod) & (d["view_subset"] == v)]
                if len(r):
                    r = r.iloc[0]
                    y = k + (j - 0.5) * 0.28
                    ax.errorbar(r.auroc_est, y, xerr=[[r.auroc_est - r.auroc_lo], [r.auroc_hi - r.auroc_est]], fmt=mk,
                                color=COLORS[mod], mfc=COLORS[mod] if v == "PA" else "white", capsize=2, ms=6)
        ax.set_yticks(range(len(MODELS)), MODELS if ax is axes[0] else [])
        ax.invert_yaxis()
        ax.axvline(0.5, color="grey", lw=0.8, ls=":")
        ax.set_title(PRETTY[f] + ("  (PA = primary)" if f == "cardiomegaly" else ""))
        ax.set_xlabel("AUROC (95% CI)")
    fig.suptitle("Discrimination by view: filled circle = PA, open square = AP")
    return fig


def fig_view_signal(vs, va):
    fig, axes = panels(14, 4.2, sharey=True)
    for ax, f in zip(axes, FINDINGS):
        d = vs[vs["finding"] == f].set_index("model").reindex(MODELS)
        x = np.arange(len(MODELS))
        for k, (col, label, alpha) in enumerate((("auroc_score_predicts_AP_all", "all images", 1.0),
                                                 ("auroc_score_predicts_AP_negatives", "images without the finding", 0.5))):
            v = d[col]
            ax.bar(x + (k - 0.5) * 0.36, v, 0.36, yerr=[v - d[col + "_lo"], d[col + "_hi"] - v],
                   color=[COLORS[m] for m in MODELS], alpha=alpha, capsize=2, label=label)
        ref = float(va[va["finding"] == f]["auroc_view_alone"].iloc[0])
        ax.axhline(ref, color="black", ls="--", lw=1)
        ax.text(2.45, ref + 0.01, "view alone → this finding", ha="right", fontsize=7)
        ax.axhline(0.5, color="grey", ls=":", lw=0.8)
        ax.set_xticks(x, MODELS)
        ax.set_title(PRETTY[f])
        ax.set_ylim(0.4, 0.9)
    axes[0].set_ylabel("AUROC for predicting AP view from the model's score")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("How much view information the model scores carry (solid = all images, pale = images without the finding)")
    return fig


def fig_view_excess(ex):
    conds = NON_ANATOMICAL
    d = ex[ex["view"].isin(["PA", "AP"])]
    fig, axes = panels(15, 4.6, sharex=True)
    for ax, f in zip(axes, FINDINGS):
        for k, mod in enumerate(MODELS):
            for j, (v, mk) in enumerate((("PA", "o"), ("AP", "s"))):
                r = d[(d["finding"] == f) & (d["model"] == mod) & (d["view"] == v)].set_index("condition").reindex(conds)
                y = np.arange(len(conds)) + (k - 1) * 0.26 + (j - 0.5) * 0.11
                ax.errorbar(r["excess_abs_dP_est"], y, xerr=[r["excess_abs_dP_est"] - r["excess_abs_dP_lo"],
                                                             r["excess_abs_dP_hi"] - r["excess_abs_dP_est"]],
                            fmt=mk, ms=4, color=COLORS[mod], mfc=COLORS[mod] if v == "PA" else "white", capsize=1.5, lw=0.8)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_yticks(range(len(conds)), conds if ax is axes[0] else [])
        ax.invert_yaxis()
        ax.set_title(PRETTY[f])
        ax.set_xlabel("mean |ΔP|: condition minus area-matched random mask")
    fig.suptitle("Non-anatomical masking beyond its control, by view (right of 0 = more than a random mask; "
                 "filled = PA, open = AP; colours = models)")
    return fig


def fig_target_vs_random(tv):
    subs = ["all", "PA", "AP", "view_standardised"]
    fig, axes = plt.subplots(2, len(FINDINGS), figsize=(5 * len(FINDINGS), 7), sharex="row")
    for r, (key, label) in enumerate((("dP_contrast", "mean |ΔP|: target minus random area"),
                                      ("auroc_loss_contrast", "AUROC lost: target minus random area"))):
        for ax, f in zip(axes[r], FINDINGS):
            for k, mod in enumerate(MODELS):
                for j, sub in enumerate(subs):
                    d = tv[(tv["finding"] == f) & (tv["model"] == mod) & (tv["view_subset"] == sub)]
                    if len(d):
                        d = d.iloc[0]
                        y = j + (k - 1) * 0.2
                        ax.errorbar(d[f"{key}_est"], y, xerr=[[d[f"{key}_est"] - d[f"{key}_lo"]], [d[f"{key}_hi"] - d[f"{key}_est"]]],
                                    fmt="o", ms=4, color=COLORS[mod], capsize=2, lw=1)
            ax.axvline(0, color="black", lw=0.8)
            ax.set_yticks(range(len(subs)), subs if ax is axes[r][0] else [])
            ax.invert_yaxis()
            ax.set_title(PRETTY[f] if r == 0 else "")
            ax.set_xlabel(label)
    fig.suptitle("Is hiding the target worse than hiding a random area of the same size? (right of 0 = yes; colours = models)")
    fig.subplots_adjust(hspace=0.45)
    return fig


def fig_fill_robustness(fc):
    fills = ["black", "mean_grey", "blur"]
    fig, axes = plt.subplots(2, len(FINDINGS), figsize=(5 * len(FINDINGS), 6.5), sharex="row")
    shades = {"black": "#222222", "mean_grey": "#888888", "blur": "#c0392b"}
    for r, (key, label) in enumerate((("dP_contrast", "mean |ΔP|: target minus random"),
                                      ("auroc_loss_contrast", "AUROC lost: target minus random"))):
        for ax, f in zip(axes[r], FINDINGS):
            for k, mod in enumerate(MODELS):
                for j, fill in enumerate(fills):
                    d = fc[(fc["finding"] == f) & (fc["model"] == mod) & (fc["fill"] == fill)]
                    if len(d):
                        d = d.iloc[0]
                        y = k + (j - 1) * 0.22
                        ax.errorbar(d[f"{key}_est"], y, xerr=[[d[f"{key}_est"] - d[f"{key}_lo"]], [d[f"{key}_hi"] - d[f"{key}_est"]]],
                                    fmt="o", ms=4, color=shades[fill], capsize=2, lw=1, label=fill if (k == 0) else None)
            ax.axvline(0, color="black", lw=0.8)
            ax.set_yticks(range(len(MODELS)), MODELS if ax is axes[r][0] else [])
            ax.invert_yaxis()
            ax.set_title(PRETTY[f] if r == 0 else "")
            ax.set_xlabel(label)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Does the target-versus-random conclusion depend on how the region is filled? (same 8,013 images for every fill)")
    fig.subplots_adjust(hspace=0.45)
    return fig


def fig_ctr(cb):
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6), sharex=True)
    for ax, sub in zip(axes, ("PA", "AP", "all")):
        d = cb[cb["view_subset"] == sub].reset_index(drop=True)
        for i, r in d.iterrows():
            ax.errorbar(r.auroc_est, i, xerr=[[r.auroc_est - r.auroc_lo], [r.auroc_hi - r.auroc_est]], fmt="o", capsize=2,
                        color="black" if r.score.startswith("CTR") else COLORS.get(r.score.replace("model ", ""), "grey"))
        ax.set_yticks(range(len(d)), [s.replace(" (heart width / lung width)", "") for s in d["score"]] if sub == "PA" else [])
        ax.invert_yaxis()
        ax.axvline(0.5, color="grey", ls=":", lw=0.8)
        ax.set_title(f"{sub}" + ("  (primary)" if sub == "PA" else ""))
        ax.set_xlabel("cardiomegaly AUROC")
    fig.suptitle("Cardiomegaly: cardiothoracic ratio from the masks versus the frozen models")
    return fig


def fig_gradcam_link(gl):
    fig, ax = plt.subplots(figsize=(9, 4.6))
    labels, k = [], 0
    for f in FINDINGS:
        for region, mk in (("target", "o"), ("outside the thorax", "s")):
            for mod in MODELS:
                d = gl[(gl["finding"] == f) & (gl["model"] == mod) & (gl["region"] == region)]
                if len(d):
                    d = d.iloc[0]
                    ax.errorbar(d.spearman_est, k, xerr=[[d.spearman_est - d.spearman_lo], [d.spearman_hi - d.spearman_est]],
                                fmt=mk, color=COLORS[mod], capsize=2, mfc=COLORS[mod] if region == "target" else "white")
                    labels.append(f"{PRETTY[f].split('/')[0]} · {region.split()[0]} · {mod}")
                    k += 1
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    ax.invert_yaxis()
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Spearman correlation (Grad-CAM enrichment vs score drop when that region is hidden)")
    ax.set_title("Does Grad-CAM agree with masking? (positive images; filled = target, open = outside the thorax)")
    return fig


def fig_no_finding(nf):
    conds = list(dict.fromkeys(nf["condition"]))
    conds = [c for c in conds if c != "baseline"]
    fig, ax = plt.subplots(figsize=(8, 4))
    for k, mod in enumerate(MODELS):
        d = nf[nf["model"] == mod].set_index("condition").reindex(conds)
        x = np.arange(len(conds)) + (k - 1) * 0.25
        ax.bar(x, d["flip_rate"], 0.25, yerr=[d["flip_rate"] - d["flip_rate_lo"], d["flip_rate_hi"] - d["flip_rate"]],
               color=COLORS[mod], label=mod, capsize=2)
    ax.set_xticks(range(len(conds)), conds)
    ax.set_ylabel("share of images whose No Finding call changes")
    ax.set_title("Derived No Finding under non-anatomical masking")
    ax.legend(frameon=False)
    return fig


def fig_fills(s):
    s = s[(s["sample"] == "fill_subset") & (s["condition"] == "target_masked")]
    fig, ax = plt.subplots(figsize=(8, 4))
    fills = ["black", "mean_grey", "blur"]
    for k, fill in enumerate(fills):
        d = s[s["fill"] == fill].pivot_table(index="finding", columns="model", values="delta_auroc").reindex(
            index=FINDINGS, columns=MODELS)
        for j, mod in enumerate(MODELS):
            ax.bar(np.arange(len(FINDINGS)) + (k - 1) * 0.27 + (j - 1) * 0.08, d[mod], 0.08, color=COLORS[mod], alpha=0.35 + 0.3 * k)
    ax.set_xticks(range(len(FINDINGS)), [PRETTY[f] for f in FINDINGS])
    ax.set_ylabel("ΔAUROC when the target region is hidden")
    ax.set_title("Fill robustness: black (light) → mean grey → blur (dark); colours = models")
    return fig


def fig_calibration(work: Path):
    idx = pd.read_csv(work / "tables" / "nih_eval_index.csv")
    fig, axes = panels(14, 4.4)
    for mod in MODELS:
        p = work / "predictions" / f"nih_{mod}_baseline.csv"
        if not p.exists():
            continue
        pr = pd.read_csv(p)
        te = (idx["role"] == "test").to_numpy()
        for ax, f in zip(axes, FINDINGS):
            y, s = idx.loc[te, f].to_numpy(), pr.loc[te, f].to_numpy()
            b = np.minimum((s * 10).astype(int), 9)
            xs = [s[b == k].mean() for k in range(10) if (b == k).sum() >= 20]
            ys = [y[b == k].mean() for k in range(10) if (b == k).sum() >= 20]
            ax.plot(xs, ys, "o-", ms=3, color=COLORS[mod], label=mod)
    for ax, f in zip(axes, FINDINGS):
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax.set_title(PRETTY[f])
        ax.set_xlabel("mean predicted probability")
    axes[0].set_ylabel("observed prevalence")
    axes[0].legend(frameon=False)
    fig.suptitle("Reliability of the frozen models on NIH test images (bins with at least 20 images)")
    return fig


# ------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work-dir", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(ROOT, dataset="nih_cxr14")
    work = Path(args.work_dir) if args.work_dir else Path(cfg["paths"]["work_dir"])
    R = Report(work)

    build_tables(R)
    R.figure("F1_baseline_auroc", fig_baseline, "run Step 3b", b=R.read("results/baseline_metrics.csv"))
    summ = R.read("results/masking_summary.csv")
    R.figure("F2_delta_auroc_by_condition", fig_delta_auroc, "run Step 6b", s=summ)
    R.figure("F3_probability_change_heatmap", fig_dp_heatmap, "run Step 6b", s=summ)
    R.figure("F4_gradcam_enrichment", fig_gradcam, "run Step 7",
             per_image=R.read("results/gradcam_per_image.csv", usecols=["model", "finding", "label", "E_target", "E_outside"]))
    R.figure("F8_nonanatomical_vs_area_control", fig_controls,
             "run Step 6 phase 'controls', then Step 8", st=R.read("results/stats_paired_tests.csv"))
    R.figure("F9_auroc_by_view", fig_view_auroc, "run Step 8b", vb=R.read("results/view_baseline.csv"))
    vsig, valone = R.read("results/view_signal_in_scores.csv"), R.read("results/view_alone.csv")
    if vsig is not None and valone is not None:
        R.figure("F10_view_signal_in_scores", fig_view_signal, "run Step 8b", vs=vsig, va=valone)
    else:
        R.skipped.append("figure F10_view_signal_in_scores: run Step 8b")
    R.figure("F11_nonanatomical_excess_by_view", fig_view_excess, "run Step 8b",
             ex=R.read("results/view_nonanatomical_excess.csv"))
    R.figure("F12_target_vs_random_by_view", fig_target_vs_random, "run Step 8c", tv=R.read("results/target_vs_random_auroc.csv"))
    R.figure("F13_fill_robustness", fig_fill_robustness, "run Step 8c", fc=R.read("results/fill_robustness_contrasts.csv"))
    R.figure("F14_cardiothoracic_ratio_vs_models", fig_ctr, "run Step 5b", cb=R.read("results/ctr_baseline.csv"))
    R.figure("F15_gradcam_vs_masking", fig_gradcam_link, "run Step 8c", gl=R.read("results/gradcam_masking_link.csv"))
    R.figure("F5_no_finding_flip_rate", fig_no_finding, "run Step 6b", nf=R.read("results/masking_no_finding.csv"))
    R.figure("F6_fill_robustness", fig_fills, "no fill-subset results", s=summ)
    if (work / "tables" / "nih_eval_index.csv").exists() and (work / "predictions").exists():
        fig = fig_calibration(work)
        fig.savefig(R.fdir / "F7_calibration.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        R.figures.append("F7_calibration")
    else:
        R.skipped.append("figure F7_calibration: baseline predictions missing")

    # one workbook and one markdown file with every table
    try:
        with pd.ExcelWriter(work / "report" / "chapter4_tables.xlsx") as xl:
            for name, df in R.tables.items():
                df.to_excel(xl, sheet_name=name[:31], index=False)
    except ImportError:
        R.skipped.append("chapter4_tables.xlsx: openpyxl not installed (the CSV files were still written)")
    with open(work / "report" / "tables.md", "w", encoding="utf-8") as f:
        for name, df in R.tables.items():
            f.write(f"## {name}\n\n{df.to_markdown(index=False) if _has_tabulate() else df.to_string(index=False)}\n\n")

    manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    tables=sorted(R.tables), figures=R.figures, skipped=R.skipped,
                    sources={str(p.relative_to(work)): hashlib.md5(p.read_bytes()).hexdigest() for p in sorted(R.sources)})
    (work / "report" / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Step 9: {len(R.tables)} tables and {len(R.figures)} figures written to {work / 'report'}")
    for s in R.skipped:
        print("  skipped:", s)
    return 0


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    sys.exit(main())
