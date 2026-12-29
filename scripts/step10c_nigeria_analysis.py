"""Step 10c: label-free statistics, NIH comparison, tables and figures for the Nigerian images.

Needs only numpy / pandas / scipy / matplotlib (no GPU, no torch). One command rebuilds every Nigerian table and figure
from the files saved by step10a and step10b.

Usage:
    python scripts/step10c_nigeria_analysis.py --nih-results /path/to/results
    python scripts/step10c_nigeria_analysis.py --nih-results /path/to/results --nih-masking-dir /path/to/masking

--nih-results      the NIH `results` folder (baseline_metrics.csv, masking_summary.csv, masking_no_finding.csv,
                   stats_decision_rule.csv, gradcam_per_image.csv, ctr_plausibility.csv)
--nih-masking-dir  optional: the NIH `masking` folder, for an exact Mann-Whitney comparison of |dP|

Writes <work>/report/tables/N*.csv, <work>/report/figures/FN*.png, <work>/report/nigeria_tables.xlsx and
<work>/report/nigeria_summary.md. Nothing written here contains patient images or original file names.
"""
import argparse
import os
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from shortcut_cxr import nigeria_analysis as na  # noqa: E402
from shortcut_cxr.config import EnvironmentNotAllowed, load_config  # noqa: E402
from shortcut_cxr.env import set_seed  # noqa: E402
from shortcut_cxr.findings import FINDINGS, PRETTY, load_fixed_thresholds, default_thresholds_path  # noqa: E402
from shortcut_cxr.experiments import TARGET_COLS  # noqa: E402

SITE = os.environ.get("STEP10_SITE", "Nigeria")           # label used in figures and summaries
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID_C = "#191919", "#666666", "#e3e3e3"
COND_ORDER = ["target_masked", "target_only", "cross_masked", "random_area_matched", "border", "corners",
              "marker_text", "nonanatomical"]
NICE = {**{f: PRETTY[f] for f in FINDINGS}, "no_finding (none flagged)": "No Finding (derived)",
        "no_finding (none flagged)": "No Finding (derived)"}
MODEL_NAME = {"chex": "CheXpert", "pc": "PadChest", "mimic_ch": "MIMIC-CXR"}


def read_opt(path):
    path = Path(path)
    return pd.read_csv(path) if path.exists() else None


def err(est, lo, hi):
    """Error-bar half-widths that can never be negative (a percentile interval may miss a point estimate)."""
    est, lo, hi = (np.asarray(v, dtype=float) for v in (est, lo, hi))
    return [np.nan_to_num(np.clip(est - lo, 0, None)), np.nan_to_num(np.clip(hi - est, 0, None))]


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID_C)
    ax.tick_params(colors=MUTED, labelsize=8, length=2)
    ax.grid(axis="x", color=GRID_C, linewidth=0.6)
    ax.set_axisbelow(True)


def fig_flag_rates(base: pd.DataFrame, path):
    models = list(dict.fromkeys(base["model"]))
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, model in zip(axes, models):
        d = base[base["model"] == model].reset_index(drop=True)
        y = np.arange(len(d))[::-1]
        ax.errorbar(d["flag_rate"], y + 0.12, xerr=err(d["flag_rate"], d["flag_lo"], d["flag_hi"]),
                    fmt="o", color=BLUE, ms=6, lw=1.6, capsize=0, label=f"{SITE} (95% CI)")
        ax.plot(d["nih_flag_rate"], y - 0.12, "D", color=ORANGE, ms=6, label="NIH test set")
        ax.set_yticks(y)
        ax.set_yticklabels([NICE.get(t, t) for t in d["target"]], fontsize=8, color=INK)
        ax.set_xlim(0, 1)
        ax.set_xlabel("Share of images flagged at the fixed NIH threshold", fontsize=8, color=MUTED)
        ax.set_title(MODEL_NAME.get(model, model), fontsize=10, color=INK, loc="left")
        style(ax)
    axes[0].legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_masking(summ: pd.DataFrame, path):
    s = summ[summ["fill"] == "black"]
    models = list(dict.fromkeys(s["model"]))
    findings = TARGET_COLS
    fig, axes = plt.subplots(len(models), len(findings), figsize=(4.0 * len(findings), 2.9 * len(models)),
                             sharex=True, sharey=False, squeeze=False)
    for i, model in enumerate(models):
        for j, finding in enumerate(findings):
            ax = axes[i, j]
            d = s[(s["model"] == model) & (s["finding"] == finding)].set_index("condition").reindex(COND_ORDER)
            y = np.arange(len(COND_ORDER))[::-1]
            ax.errorbar(d["dp_abs_mean"], y + 0.12, xerr=err(d["dp_abs_mean"], d["dp_abs_mean_lo"], d["dp_abs_mean_hi"]),
                        fmt="o", color=BLUE, ms=5, lw=1.4, capsize=0, label=f"{SITE} (95% CI)")
            ax.plot(d["nih_dp_abs_mean"], y - 0.12, "D", color=ORANGE, ms=5, label="NIH test set")
            ax.set_yticks(y)
            ax.set_yticklabels(COND_ORDER, fontsize=7, color=INK)
            if i == 0:
                ax.set_title(NICE[finding], fontsize=9, color=INK, loc="left")
            if j == 0:
                ax.set_ylabel(MODEL_NAME.get(model, model), fontsize=9, color=INK)
            if i == len(models) - 1:
                ax.set_xlabel("Mean |change in probability|", fontsize=8, color=MUTED)
            style(ax)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, frameon=False, loc="upper right", ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_gradcam(g_nig: pd.DataFrame, g_nih: pd.DataFrame | None, path):
    models = list(dict.fromkeys(g_nig["model"]))
    fig, axes = plt.subplots(2, len(TARGET_COLS), figsize=(4.2 * len(TARGET_COLS), 6), squeeze=False, sharey="row")
    for r, measure in enumerate(["E_target", "E_outside"]):
        for c, finding in enumerate(TARGET_COLS):
            ax = axes[r, c]
            data, colors, pos = [], [], []
            for k, m in enumerate(models):
                a = g_nig[(g_nig["model"] == m) & (g_nig["finding"] == finding)][measure].dropna().to_numpy()
                data.append(a); colors.append(BLUE); pos.append(k * 3)
                if g_nih is not None:
                    b = g_nih[(g_nih["model"] == m) & (g_nih["finding"] == finding)][measure].dropna().to_numpy()
                    data.append(b); colors.append(ORANGE); pos.append(k * 3 + 1)
            bp = ax.boxplot(data, positions=pos, widths=0.8, patch_artist=True, showfliers=False,
                            medianprops=dict(color=INK, linewidth=1.4), whiskerprops=dict(color=MUTED),
                            capprops=dict(color=MUTED))
            for patch, col in zip(bp["boxes"], colors):
                patch.set_facecolor(col); patch.set_alpha(0.75); patch.set_edgecolor(col)
            ax.axhline(1, color=MUTED, lw=0.8, ls="--")
            ax.set_xticks([k * 3 + 0.5 for k in range(len(models))])
            ax.set_xticklabels([MODEL_NAME.get(m, m) for m in models], fontsize=8, color=INK)
            ax.set_title(NICE[finding], fontsize=9, color=INK, loc="left") if r == 0 else None
            ax.set_ylabel(("Enrichment inside target" if measure == "E_target" else "Enrichment outside thorax")
                          if c == 0 else "", fontsize=8, color=MUTED)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.tick_params(colors=MUTED, labelsize=8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=BLUE, alpha=0.75), plt.Rectangle((0, 0), 1, 1, color=ORANGE, alpha=0.75)]
    axes[0, 0].legend(handles, [f"{SITE} (all images)", "NIH test set (all images)"], fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_nf(nf: pd.DataFrame, path):
    d = nf[nf["condition"] != "baseline"]
    models = list(dict.fromkeys(d["model"]))
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 3.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, models):
        x = d[d["model"] == m]
        y = np.arange(len(x))[::-1]
        ax.errorbar(x["flip_rate"], y + 0.12, xerr=err(x["flip_rate"], x["flip_lo"], x["flip_hi"]),
                    fmt="o", color=BLUE, ms=5, lw=1.4, capsize=0, label=f"{SITE} (95% CI)")
        ax.plot(x["nih_flip_rate"], y - 0.12, "D", color=ORANGE, ms=5, label="NIH test set")
        ax.set_yticks(y)
        ax.set_yticklabels(x["condition"], fontsize=8, color=INK)
        ax.set_xlabel("Share whose No Finding call changed", fontsize=8, color=MUTED)
        ax.set_title(MODEL_NAME.get(m, m), fontsize=10, color=INK, loc="left")
        style(ax)
    axes[0].legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def md_table(df: pd.DataFrame, digits: int = 3) -> str:
    d = df.copy()
    for c in d.columns:
        if d[c].dtype.kind == "f":
            d[c] = d[c].map(lambda v: "" if v != v else f"{v:.{digits}g}")
    head = "| " + " | ".join(map(str, d.columns)) + " |"
    sep = "|" + "---|" * len(d.columns)
    body = ["| " + " | ".join(map(str, r)) + " |" for r in d.astype(str).to_numpy()]
    return "\n".join([head, sep] + body)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", nargs="+", default=["chex", "pc", "mimic_ch"])
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--nih-results", default=None)
    ap.add_argument("--nih-masking-dir", default=None)
    ap.add_argument("--thresholds", default=default_thresholds_path(ROOT))
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--dp-min", type=float, default=0.10)
    args = ap.parse_args(argv)

    try:
        cfg = load_config(ROOT, dataset=os.environ.get("STEP10_DATASET", "nigerian_local"))
    except EnvironmentNotAllowed as err:
        print(f"REFUSED: {err}")
        return 2
    set_seed(cfg["seed"], cfg["deterministic"])
    work = Path(args.work_dir) if args.work_dir else Path(cfg["paths"]["work_dir"]) / "nigeria"
    thresholds = load_fixed_thresholds(args.thresholds)["thresholds"]
    out_t, out_f = work / "report" / "tables", work / "report" / "figures"
    out_t.mkdir(parents=True, exist_ok=True)
    out_f.mkdir(parents=True, exist_ok=True)

    nih = Path(args.nih_results) if args.nih_results else None
    nih_metrics = read_opt(nih / "baseline_metrics.csv") if nih else None
    nih_nf = read_opt(nih / "masking_no_finding.csv") if nih else None
    nih_mask = read_opt(nih / "masking_summary.csv") if nih else None
    nih_dec = read_opt(nih / "stats_decision_rule.csv") if nih else None
    nih_ctr = read_opt(nih / "ctr_plausibility.csv") if nih else None
    g_nih = read_opt(nih / "gradcam_per_image.csv") if nih else None
    if nih is None:
        print("NOTE: no --nih-results given: the NIH columns and the NIH comparisons are left empty.")

    table = pd.read_csv(work / "tables" / "nigeria_rows.csv", keep_default_na=False)
    rows = pd.read_csv(work / "masking" / "rows.csv")
    preds = {m: pd.read_csv(work / "predictions" / f"nigeria_{m}_baseline.csv") for m in args.weights}
    stores = {m: na.load_store(work / "masking", m) for m in args.weights}
    tables = {}

    # ---- N1 cohort
    qc = pd.read_csv(work / "results" / "nigeria_qc_summary.csv")
    audit = pd.read_csv(work / "results" / "nigeria_anonymisation_audit.csv")
    tables["N1_cohort_and_segmentation_qc"] = qc
    tables["N1b_anonymisation_audit"] = audit
    if nih_ctr is not None:
        tables["N1c_ctr_nih_reference"] = nih_ctr

    # ---- N2 baseline and N3 agreement
    base = na.baseline_table(preds, thresholds, nih_metrics, nih_nf)
    tables["N2_baseline_flag_rates"] = base
    tables["N3_model_agreement"] = na.agreement_table(preds, thresholds)

    # ---- masking
    chg = na.per_image_changes(stores, rows, thresholds)
    summ = na.summarise_changes(chg, nih_mask, nih_dec, args.boot, cfg["seed"])
    tables["N4_masking_probability_change"] = summ[summ["fill"] == "black"]
    tables["N6_fill_robustness"] = summ[summ["condition"].isin(na.FAMILY_B + ["random_area_matched"])]
    tables["N6b_fill_agreement"] = na.fill_agreement(chg)
    tables["N7_no_finding_under_masking"] = na.nf_table(stores, rows, thresholds, nih_nf, args.boot, cfg["seed"])

    # ---- Grad-CAM
    g_path = work / "results" / "nigeria_gradcam_per_image.csv"
    g_nig = pd.read_csv(g_path) if g_path.exists() else None
    e_out = {}
    if g_nig is not None:
        fl = g_nig[(g_nig["flagged"] == 1) & ~g_nig["cam_zero"].astype(bool)]
        e_out = {k: float(v["E_outside"].median()) for k, v in fl.groupby(["model", "finding"]) if len(v) >= 10}
        gsum, gcomp = na.gradcam_tables(g_nig, g_nih, None, 1000, cfg["seed"])
        tables["N8_gradcam_summary"] = gsum
        if len(gcomp):
            tables["N8b_gradcam_nih_vs_nigeria"] = gcomp
        tables["N9_gradcam_vs_masking"] = na.gradcam_masking_link(g_nig, chg, 1000, cfg["seed"])
    else:
        print("NOTE: no Grad-CAM file found (step10b was run with --skip-gradcam): Grad-CAM tables are skipped.")

    # ---- tests and the decision rule
    tests, dec = na.contrast_tests(chg, e_out, args.alpha, args.dp_min, nih_dec)
    tables["N5_paired_tests_holm"] = tests
    tables["N5b_decision_rule_probability_arm"] = dec
    if args.nih_masking_dir:
        ex = na.exact_dp_comparison(args.nih_masking_dir, chg, args.weights)
        tables["N10_abs_dp_nih_vs_nigeria"] = ex
    tables["N11_not_testable_without_labels"] = na.NOT_TESTABLE

    for name, df in tables.items():
        df.to_csv(out_t / f"{name}.csv", index=False)
    with pd.ExcelWriter(work / "report" / "nigeria_tables.xlsx") as xw:
        for name, df in tables.items():
            df.to_excel(xw, sheet_name=name[:31], index=False)

    fig_flag_rates(base, out_f / "FN1_flag_rates_nigeria_vs_nih.png")
    fig_masking(summ, out_f / "FN2_masking_abs_dp_nigeria_vs_nih.png")
    fig_nf(tables["N7_no_finding_under_masking"], out_f / "FN4_no_finding_flip_rate.png")
    if g_nig is not None:
        fig_gradcam(g_nig, g_nih, out_f / "FN3_gradcam_enrichment.png")

    # ---- summary text (numbers only; the interpretation is yours to write)
    lines = [f"# {SITE} images: label-free results (generated)", "",
             f"Images read: {int(qc.n_images.iloc[0])}; regions usable for masking and Grad-CAM: {int(qc.n_used.iloc[0])}. "
             "Thresholds are the NIH validation thresholds; nothing was refitted.", "",
             "## Share flagged at the fixed NIH thresholds", md_table(base[["model", "target", "n_images", "flag_rate",
                                                                            "flag_lo", "flag_hi", "nih_flag_rate",
                                                                            "diff_vs_nih", "p_vs_nih_holm"]]), ""]
    d_sig = dec[dec["probability_arm_flag"]] if len(dec) else dec
    lines += ["## Decision rule, probability arm only (the AUROC arm needs labels)",
              f"{len(d_sig)} of {len(dec)} model x finding x condition cells have a significant, "
              f"median |dP| >= {args.dp_min} effect; "
              f"{int(dec['flagged_probability_arm_only'].sum()) if len(dec) else 0} of them also exceed the area-matched control."]
    if "same_probability_arm_as_nih" in dec:
        lines.append(f"Same probability-arm outcome as NIH in {int(dec['same_probability_arm_as_nih'].sum())} of "
                     f"{int(dec['same_probability_arm_as_nih'].notna().sum())} cells.")
    lines += ["", "## What could not be tested without labels", md_table(na.NOT_TESTABLE), ""]
    (work / "report" / "nigeria_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {len(tables)} tables, figures and nigeria_summary.md to {work / 'report'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
