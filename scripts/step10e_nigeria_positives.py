"""Step 10e: POSITIVES-ONLY analysis of the Nigerian images (run AFTER step10a, 10b and 10d).

Why: the folders only say which finding an image HAS. An image in the pneumonia folder may also show cardiomegaly, so
"images from the other folders are negative" is not safe, and AUROC / specificity are not trustworthy. A folder's own
images are reliable positives. This script therefore uses, for each finding, ONLY the images of that finding's folder:

  P1  sensitivity at the fixed NIH thresholds (+ how often the model also flags the other folders: NOT a specificity)
  P2  masking on the positives: does hiding non-anatomical areas change the answer more than an area-matched random mask?
      (probability arm of the decision rule; the AUROC arm needs negatives and is not used)
  P3  sanity check: hiding the finding's own region should lower the score of a true positive more than a random mask
  P4  Grad-CAM attention on the positives, Nigeria versus NIH positives

Usage:  python scripts/step10e_nigeria_positives.py --work-dir <same as before> --nih-results <NIH results folder>
Needs <work>/tables/nigeria_labels_pseudonymised.csv, which step10d writes.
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
from shortcut_cxr.findings import FINDINGS, PRETTY, load_fixed_thresholds, default_thresholds_path  # noqa: E402
from shortcut_cxr.experiments import BASELINE_KEY, TARGET_COLS  # noqa: E402
from shortcut_cxr.nigeria import wilson_ci  # noqa: E402
from shortcut_cxr.stats import holm_adjust, mannwhitney_independent, wilcoxon_paired  # noqa: E402

SITE = os.environ.get("STEP10_SITE", "Nigeria")           # label used in figures and summaries
BLUE, ORANGE = "#257de0", "#f47230"
MODEL_NAME = {"chex": "CheXpert", "pc": "PadChest", "mimic_ch": "MIMIC-CXR"}
NICE = {**{f: PRETTY[f] for f in FINDINGS}, "no_finding (none flagged)": "No Finding (derived)",
        "no_finding (none flagged)": "No Finding (derived)"}
NIH_NAME = {f: ("cardiomegaly_all_views" if f == "cardiomegaly" else f) for f in FINDINGS}


def err(est, lo, hi):
    est, lo, hi = (np.asarray(v, float) for v in (est, lo, hi))
    return [np.nan_to_num(np.clip(est - lo, 0, None)), np.nan_to_num(np.clip(hi - est, 0, None))]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", nargs="+", default=["chex", "pc", "mimic_ch"])
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--nih-results", default=None)
    ap.add_argument("--thresholds", default=default_thresholds_path(ROOT))
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--dp-min", type=float, default=0.10)
    ap.add_argument("--min-pos", type=int, default=10, help="fewer positives than this: results are marked exploratory")
    args = ap.parse_args(argv)

    try:
        cfg = load_config(ROOT, dataset=os.environ.get("STEP10_DATASET", "nigerian_local"))
    except EnvironmentNotAllowed as err_:
        print(f"REFUSED: {err_}")
        return 2
    work = Path(args.work_dir) if args.work_dir else Path(cfg["paths"]["work_dir"]) / "nigeria"
    thresholds = load_fixed_thresholds(args.thresholds)["thresholds"]
    out_t, out_f = work / "report" / "tables", work / "report" / "figures"
    out_t.mkdir(parents=True, exist_ok=True)
    out_f.mkdir(parents=True, exist_ok=True)
    nih = Path(args.nih_results) if args.nih_results else None
    nih_metrics = pd.read_csv(nih / "baseline_metrics.csv") if nih and (nih / "baseline_metrics.csv").exists() else None
    g_nih = pd.read_csv(nih / "gradcam_per_image.csv") if nih and (nih / "gradcam_per_image.csv").exists() else None

    lab_path = work / "tables" / "nigeria_labels_pseudonymised.csv"
    if not lab_path.exists():
        print("Run step10d first: it writes the pseudonymised labels this step needs.")
        return 1
    labels = pd.read_csv(lab_path).set_index("image_id")
    table = pd.read_csv(work / "tables" / "nigeria_rows.csv", keep_default_na=False)
    patients = pd.Series(table["patient_id"].to_numpy(), index=table["image_id"])
    preds = {m: pd.read_csv(work / "predictions" / f"nigeria_{m}_baseline.csv") for m in args.weights}
    rows = pd.read_csv(work / "masking" / "rows.csv")
    stores = {m: na.load_store(work / "masking", m) for m in args.weights}
    tables = {}

    def positives_mask(df, f):
        return (labels[f].reindex(df["image_id"]).to_numpy() == 1)

    # ---- P1 sensitivity
    p1 = []
    for m, df in preds.items():
        thr_m = thresholds[m]
        for f in TARGET_COLS:
            is_pos = positives_mask(df, f)
            s = df[f].to_numpy()
            thr = thr_m[f]
            k, n = int((s[is_pos] >= thr).sum()), int(is_pos.sum())
            lo, hi = wilson_ci(k, n)
            other = ~is_pos
            row = dict(model=m, finding=f, n_positives=n, threshold=thr, n_flagged=k, sensitivity=k / n if n else np.nan,
                       sens_lo=lo, sens_hi=hi, median_score_positives=float(np.median(s[is_pos])) if n else np.nan,
                       flag_rate_other_folders=float((s[other] >= thr).mean()) if other.any() else np.nan,
                       exploratory=bool(n < args.min_pos))
            if nih_metrics is not None:
                r = nih_metrics[(nih_metrics["subset"] == "pass") & (nih_metrics["model"] == m)
                                & (nih_metrics["finding"] == NIH_NAME[f])]
                if len(r) == 1:
                    row["nih_sensitivity"] = float(r.iloc[0]["sens"])
                    row["sens_diff_vs_nih"] = row["sensitivity"] - row["nih_sensitivity"]
            p1.append(row)
    tables["P1_sensitivity_positives"] = pd.DataFrame(p1)

    # ---- P2 / P3 masking on the positives
    pos = rows["pos"].to_numpy()
    img = rows["image_id"].to_numpy()
    pat = rows["patient_id"].to_numpy()
    res = []
    for m, store in stores.items():
        base3 = store.get(BASELINE_KEY, pos)
        for f in TARGET_COLS:
            col = na.COL[f]
            ok = (labels[f].reindex(img).to_numpy() == 1)
            n = int(ok.sum())
            if n < 2:
                continue
            thr = thresholds[m][f]
            base, pt, p_ = base3[ok, col], pat[ok], pos[ok]
            for c in na.FAMILY_D:
                masked = store.get(("black", c, "", 0), pos)[ok, col]
                d = masked - base
                w = wilcoxon_paired(d, pt)
                places = store.placements("black", f"area_control_{c}", "")
                row = dict(model=m, finding=f, condition=c, n_images=n, median_dp_signed=float(np.median(d)),
                           median_dp_abs=float(np.median(np.abs(d))), mean_dp_abs=float(np.abs(d).mean()),
                           p_dp_raw=w["p"],
                           lost_detection_rate=float(((base >= thr) & (masked < thr)).sum() / max((base >= thr).sum(), 1)),
                           exploratory=bool(n < args.min_pos))
                if places:
                    ctrl = [store.get(("black", f"area_control_{c}", "", q), pos)[ok, col] for q in places]
                    dd = np.abs(masked - base) - np.mean([np.abs(x - base) for x in ctrl], axis=0)
                    wc = wilcoxon_paired(dd, pt)
                    row.update(mean_dp_abs_control=float(np.mean([np.abs(x - base).mean() for x in ctrl])),
                               mean_diff_vs_control=float(dd.mean()), p_vs_control_raw=wc["p"])
                res.append(row)
    p2 = pd.DataFrame(res)
    p2["p_dp_holm"] = holm_adjust(p2["p_dp_raw"].to_numpy())
    p2["p_vs_control_holm"] = holm_adjust(p2["p_vs_control_raw"].to_numpy())
    p2["exceeds_control"] = (p2["p_vs_control_holm"] < args.alpha) & (p2["mean_diff_vs_control"] > 0)
    p2["flag_probability_arm"] = (p2["p_dp_holm"] < args.alpha) & (p2["median_dp_abs"] >= args.dp_min)
    p2["decision"] = np.select(
        [p2["flag_probability_arm"] & p2["exceeds_control"], p2["flag_probability_arm"]],
        ["consistent with shortcut reliance (probability arm only)",
         "effect not larger than an area-matched random mask (not attributed to non-anatomical content)"],
        "no evidence of shortcut reliance")
    tables["P2_masking_on_positives"] = p2

    p3 = []
    for m, store in stores.items():
        base3 = store.get(BASELINE_KEY, pos)
        for f in TARGET_COLS:
            col = na.COL[f]
            ok = (labels[f].reindex(img).to_numpy() == 1)
            places = store.placements("black", "random_area_matched", f)
            if ok.sum() < 2 or not places:
                continue
            base, pt = base3[ok, col], pat[ok]
            tgt = store.get(("black", "target_masked", f, 0), pos)[ok, col] - base
            rnd = np.mean([store.get(("black", "random_area_matched", f, q), pos)[ok, col] - base for q in places], axis=0)
            w = wilcoxon_paired(tgt - rnd, pt)
            p3.append(dict(model=m, finding=f, n_images=int(ok.sum()), median_dp_target_masked=float(np.median(tgt)),
                           median_dp_random_area_matched=float(np.median(rnd)),
                           median_extra_drop_from_target=float(np.median(tgt - rnd)), p_raw=w["p"]))
    p3 = pd.DataFrame(p3)
    if len(p3):
        p3["p_holm"] = holm_adjust(p3["p_raw"].to_numpy())
    tables["P3_target_vs_random_mask"] = p3

    # ---- P4 Grad-CAM on the positives
    g_path = work / "results" / "nigeria_gradcam_per_image.csv"
    if g_path.exists():
        g = pd.read_csv(g_path)
        lab_long = labels.reset_index().melt(id_vars="image_id", value_vars=TARGET_COLS, var_name="finding", value_name="label")
        g = g.merge(lab_long, on=["image_id", "finding"], how="left")
        g = g[(g["label"] == 1) & ~g["cam_zero"].astype(bool)]
        rows4 = []
        for (m, f), d in g.groupby(["model", "finding"]):
            ref = None if g_nih is None else g_nih[(g_nih["model"] == m) & (g_nih["finding"] == f) & (g_nih["label"] == 1)
                                                  & ~g_nih["cam_zero"].astype(bool)]
            for k in na.MEASURES:
                row = dict(model=m, finding=f, measure=k, n_nigeria_pos=len(d), median_nigeria=float(d[k].median()))
                if ref is not None and len(d) >= 5 and len(ref) >= 5:
                    t = mannwhitney_independent(d[k].to_numpy(float), d["patient_id"].to_numpy(),
                                                ref[k].to_numpy(float), ref["patient_id"].to_numpy())
                    row.update(n_nih_pos=t["n2"], median_nih=t["median2"], p_raw=t["p"], prob_superiority=t["prob_superiority"])
                rows4.append(row)
        p4 = pd.DataFrame(rows4)
        if "p_raw" in p4:
            p4["p_holm"] = holm_adjust(p4["p_raw"].to_numpy())
        tables["P4_gradcam_positives_vs_nih"] = p4

    for n_, df in tables.items():
        df.to_csv(out_t / f"{n_}.csv", index=False)
    with pd.ExcelWriter(work / "report" / "nigeria_positives_tables.xlsx") as xw:
        for n_, df in tables.items():
            df.to_excel(xw, sheet_name=n_[:31], index=False)

    # ---- figure: sensitivity Nigeria vs NIH
    d = tables["P1_sensitivity_positives"]
    fig, axes = plt.subplots(1, len(args.weights), figsize=(4.2 * len(args.weights), 3.2), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], args.weights):
        x = d[d["model"] == m].reset_index(drop=True)
        y_ = np.arange(len(x))[::-1]
        ax.errorbar(x["sensitivity"], y_ + 0.12, xerr=err(x["sensitivity"], x["sens_lo"], x["sens_hi"]), fmt="o", color=BLUE,
                    ms=6, lw=1.6, capsize=0, label=f"{SITE} positives (95% CI)")
        if "nih_sensitivity" in x:
            ax.plot(x["nih_sensitivity"], y_ - 0.12, "D", color=ORANGE, ms=5, label="NIH test set")
        ax.set_yticks(y_)
        ax.set_yticklabels([NICE[f] for f in x["finding"]], fontsize=8)
        ax.set_xlim(0, 1)
        ax.set_xlabel("Sensitivity at the fixed NIH threshold", fontsize=8, color="#666666")
        ax.set_title(MODEL_NAME.get(m, m), fontsize=10, loc="left")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(labelsize=8)
    axes[0, 0].legend(fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(out_f / "FP1_sensitivity_positives.png", dpi=200)
    plt.close(fig)

    nflag = int(p2["flag_probability_arm"].sum())
    nexc = int((p2["flag_probability_arm"] & p2["exceeds_control"]).sum())
    lines = [f"# {SITE} images: positives-only results (generated)", "",
             "Only images of each finding's own folder are used for that finding. AUROC and specificity are not used, "
             "because images from the other folders may also show the finding.", "",
             d.round(3).to_string(index=False), "",
             f"Masking on positives (probability arm): {nflag} of {len(p2)} model x finding x condition cells have a significant "
             f"median |dP| >= {args.dp_min}; {nexc} of them also exceed the area-matched control."]
    (work / "report" / "nigeria_positives_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"Wrote {len(tables)} tables to {out_t}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
