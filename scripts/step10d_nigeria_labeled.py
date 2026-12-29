"""Step 10d: the label-dependent analyses for the Nigerian images (run AFTER step10a, 10b and 10c).

Adds what needs a reference label: AUROC, sensitivity/specificity at the fixed NIH thresholds, calibration,
delta-AUROC under masking, the full decision rule (probability AND AUROC arm), Grad-CAM in truly positive images.

Labels file (CSV, one row per image):
    file                     original file name or stem (matched through private/key.csv), OR  image_id  (NG_0001 ...)
    pneumonia_consolidation  1 / 0   (or two columns pneumonia and consolidation: either = 1 counts as positive)
    cardiomegaly             1 / 0
    pleural_effusion         1 / 0   (a column called effusion is accepted)
    Empty cells, -1 or "uncertain" = unknown: that image is left out of that finding (as for NIH, Step 1).

Usage:
    python scripts/step10d_nigeria_labeled.py --labels nigerian_labels.csv --nih-results ../results

Writes <work>/report/tables/L*.csv, <work>/report/figures/FL*.png, nigeria_labeled_summary.md, and
<work>/tables/nigeria_labels_pseudonymised.csv (no original file names).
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
from scipy import stats as sps  # noqa: E402
from shortcut_cxr import nigeria_analysis as na  # noqa: E402
from shortcut_cxr.config import EnvironmentNotAllowed, load_config  # noqa: E402
from shortcut_cxr.env import set_seed  # noqa: E402
from shortcut_cxr.findings import FINDINGS, PRETTY, load_fixed_thresholds, default_thresholds_path  # noqa: E402
from shortcut_cxr.experiments import BASELINE_KEY, TARGET_COLS  # noqa: E402
from shortcut_cxr.metrics import auc_bootstrap, brier, ece, patient_weights, rates_bootstrap  # noqa: E402
from shortcut_cxr.stats import (delong_paired, delong_vs_controls, holm_adjust, mannwhitney_independent,  # noqa: E402
                                shortcut_decision, wilcoxon_paired)

ALIASES = {"effusion": "pleural_effusion", "pleural effusion": "pleural_effusion", "cardiomegaly": "cardiomegaly",
           "pneumonia": "pneumonia", "consolidation": "consolidation"}
SITE = os.environ.get("STEP10_SITE", "Nigeria")           # label used in figures and summaries
BLUE, ORANGE = "#257de0", "#f47230"
MODEL_NAME = {"chex": "CheXpert", "pc": "PadChest", "mimic_ch": "MIMIC-CXR"}
NICE = {**{f: PRETTY[f] for f in FINDINGS}, "no_finding (none flagged)": "No Finding (derived)",
        "no_finding (none flagged)": "No Finding (derived)"}
NIH_NAME = {f: ("cardiomegaly_all_views" if f == "cardiomegaly" else f) for f in FINDINGS}


def read_labels(path, key: pd.DataFrame, rows: pd.DataFrame) -> tuple:
    """Labels file -> (DataFrame indexed like rows with one 0/1/NaN column per finding, matching report)."""
    lab = pd.read_csv(path, keep_default_na=True)
    lab.columns = [ALIASES.get(str(c).strip().lower(), str(c).strip()) for c in lab.columns]
    if "image_id" in lab.columns:
        ids = lab["image_id"].astype(str)
    elif "file" in lab.columns:
        full = key.set_index(key["original_file"].astype(str))["image_id"]
        stem = key.assign(s=key["original_file"].map(lambda p: Path(str(p)).stem)).drop_duplicates("s", keep=False) \
            .set_index("s")["image_id"]
        base = key.assign(b=key["original_file"].map(lambda p: Path(str(p)).name)).drop_duplicates("b", keep=False) \
            .set_index("b")["image_id"]
        ids = lab["file"].astype(str).map(lambda f: full.get(f, base.get(Path(f).name, stem.get(Path(f).stem))))
    else:
        raise ValueError("labels file needs a `file` or an `image_id` column")
    lab = lab.assign(image_id=ids)
    unmatched = int(lab["image_id"].isna().sum())
    lab = lab.dropna(subset=["image_id"])
    if lab["image_id"].duplicated().any():
        raise ValueError("an image appears twice in the labels file")

    def binar(s):
        s = s.astype(str).str.strip().str.lower().replace({"1": 1, "1.0": 1, "0": 0, "0.0": 0, "true": 1, "false": 0,
                                                            "yes": 1, "no": 0})
        return pd.to_numeric(s, errors="coerce").where(lambda v: v.isin([0, 1]))
    out = pd.DataFrame({"image_id": rows["image_id"]})
    out = out.merge(lab, on="image_id", how="left")
    for c in dict.fromkeys(["pneumonia", "consolidation", *TARGET_COLS]):
        if c in out:
            out[c] = binar(out[c])
    if "pneumonia_consolidation" not in out:
        parts = [out[c] for c in ("pneumonia", "consolidation") if c in out]
        if not parts:
            raise ValueError("no pneumonia / consolidation column found")
        both = pd.concat(parts, axis=1)
        out["pneumonia_consolidation"] = both.max(axis=1).where(both.notna().any(axis=1))
        out.loc[both.eq(0).all(axis=1), "pneumonia_consolidation"] = 0
    missing = [f for f in TARGET_COLS if f not in out]
    if missing:
        raise ValueError(f"labels file lacks: {missing}")
    report = dict(rows_in_file=int(len(lab)) + unmatched, unmatched_rows=unmatched,
                  images_with_any_label=int(out[TARGET_COLS].notna().any(axis=1).sum()), images=int(len(rows)))
    keep = ["image_id"] + TARGET_COLS + (["source_folder"] if "source_folder" in out else [])
    return out[keep], report


def err(est, lo, hi):
    est, lo, hi = (np.asarray(v, float) for v in (est, lo, hi))
    return [np.nan_to_num(np.clip(est - lo, 0, None)), np.nan_to_num(np.clip(hi - est, 0, None))]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--weights", nargs="+", default=["chex", "pc", "mimic_ch"])
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--nih-results", default=None)
    ap.add_argument("--thresholds", default=default_thresholds_path(ROOT))
    ap.add_argument("--min-per-class", type=int, default=10,
                    help="AUROC-based tests need at least this many positives AND negatives (Step 8 used 20 with 24k NIH images)")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--dp-min", type=float, default=0.10)
    ap.add_argument("--auc-min", type=float, default=0.05)
    ap.add_argument("--enriched", action="store_true",
                    help="the sample was built by picking images per finding (not a random sample): prevalence, ECE and Brier are left empty")
    args = ap.parse_args(argv)

    try:
        cfg = load_config(ROOT, dataset=os.environ.get("STEP10_DATASET", "nigerian_local"))
    except EnvironmentNotAllowed as err_:
        print(f"REFUSED: {err_}")
        return 2
    set_seed(cfg["seed"], cfg["deterministic"])
    work = Path(args.work_dir) if args.work_dir else Path(cfg["paths"]["work_dir"]) / "nigeria"
    thresholds = load_fixed_thresholds(args.thresholds)["thresholds"]
    out_t, out_f = work / "report" / "tables", work / "report" / "figures"
    out_t.mkdir(parents=True, exist_ok=True)
    out_f.mkdir(parents=True, exist_ok=True)
    nih = Path(args.nih_results) if args.nih_results else None
    nih_metrics = pd.read_csv(nih / "baseline_metrics.csv") if nih and (nih / "baseline_metrics.csv").exists() else None
    nih_dec = pd.read_csv(nih / "stats_decision_rule.csv") if nih and (nih / "stats_decision_rule.csv").exists() else None
    g_nih = pd.read_csv(nih / "gradcam_per_image.csv") if nih and (nih / "gradcam_per_image.csv").exists() else None

    table = pd.read_csv(work / "tables" / "nigeria_rows.csv", keep_default_na=False)
    key = pd.read_csv(work / "private" / "key.csv")
    labels, rep = read_labels(args.labels, key, table)
    labels.to_csv(work / "tables" / "nigeria_labels_pseudonymised.csv", index=False)
    print(f"Labels: {rep['images_with_any_label']} of {rep['images']} images have a label; "
          f"{rep['unmatched_rows']} rows of the file matched no image.")
    patients = table["patient_id"].to_numpy()
    preds = {m: pd.read_csv(work / "predictions" / f"nigeria_{m}_baseline.csv") for m in args.weights}
    rows = pd.read_csv(work / "masking" / "rows.csv")
    stores = {m: na.load_store(work / "masking", m) for m in args.weights}
    tables = {}
    case_control = "source_folder" in labels.columns
    if case_control:
        print("NOTE: labels came from one folder per finding (one-vs-rest). Specificity and AUROC rest on the assumption "
              "that images from the other folders are negative; prevalence, ECE and Brier score are not meaningful and "
              "are left empty.")

    # ---- L1 label counts
    l1 = []
    for f in TARGET_COLS:
        y = labels[f].dropna()
        l1.append(dict(finding=f, n_labeled=len(y), n_positive=int(y.sum()), n_negative=int((1 - y).sum()),
                       prevalence=float(y.mean()) if len(y) else np.nan,
                       auroc_tests_possible=bool(y.sum() >= args.min_per_class and (1 - y).sum() >= args.min_per_class)))
    tables["L1_label_counts"] = pd.DataFrame(l1)
    print(tables["L1_label_counts"].to_string(index=False))
    for r in l1:
        if not r["auroc_tests_possible"]:
            print(f"WARNING: {r['finding']} has {r['n_positive']} positives / {r['n_negative']} negatives: "
                  f"AUROC-based results are marked not reportable (need {args.min_per_class} of each).")

    # ---- L2 discrimination, operating point, calibration
    l2 = []
    for m, df in preds.items():
        for f in TARGET_COLS:
            ok = labels[f].notna().to_numpy()
            y, s, pat = labels.loc[ok, f].to_numpy().astype(bool), df.loc[ok, f].to_numpy(), patients[ok]
            row = dict(model=m, finding=f, n_labeled=int(ok.sum()), n_pos=int(y.sum()), threshold=thresholds[m][f])
            if y.sum() >= 1 and (~y).sum() >= 1:
                W = patient_weights(pat, args.boot, cfg["seed"])
                a, lo, hi = auc_bootstrap(y, s, W)
                (se_, se_lo, se_hi), (sp_, sp_lo, sp_hi) = rates_bootstrap(y, s, thresholds[m][f], W)
                row.update(auroc=a, auroc_lo=lo, auroc_hi=hi, sens=se_, sens_lo=se_lo, sens_hi=se_hi,
                           spec=sp_, spec_lo=sp_lo, spec_hi=sp_hi,
                           ece=np.nan if (case_control or args.enriched) else ece(y, s), brier=np.nan if (case_control or args.enriched) else brier(y, s),
                           flag_rate=float((s >= thresholds[m][f]).mean()))
            row["reportable"] = bool(y.sum() >= args.min_per_class and (~y).sum() >= args.min_per_class)
            if nih_metrics is not None:
                r = nih_metrics[(nih_metrics["subset"] == "pass") & (nih_metrics["model"] == m)
                                & (nih_metrics["finding"] == NIH_NAME[f])]
                if len(r) == 1 and "auroc" in row:
                    r = r.iloc[0]
                    se_n = (hi - lo) / 3.92
                    se_h = (r["auroc_hi"] - r["auroc_lo"]) / 3.92
                    z = (a - r["auroc"]) / np.sqrt(se_n ** 2 + se_h ** 2) if se_n + se_h > 0 else np.nan
                    row.update(nih_auroc=r["auroc"], nih_auroc_lo=r["auroc_lo"], nih_auroc_hi=r["auroc_hi"],
                               nih_sens=r["sens"], nih_spec=r["spec"], nih_prevalence=r["prevalence"],
                               auroc_diff_vs_nih=a - r["auroc"], z_approx=z, p_approx=2 * sps.norm.sf(abs(z)))
            l2.append(row)
    l2 = pd.DataFrame(l2)
    if "p_approx" in l2:
        ok = l2["reportable"] & l2["p_approx"].notna()
        l2["p_approx_holm"] = np.nan
        l2.loc[ok, "p_approx_holm"] = holm_adjust(l2.loc[ok, "p_approx"].to_numpy())
    l2["design"] = ("one-vs-rest folders (others assumed negative)" if case_control else
                    "enriched sample with per-image labels" if args.enriched else "per-image labels")
    tables["L2_discrimination_and_operating_point"] = l2
    if case_control:   # do the folders differ in anything but the finding? (source, size, view, device, geometry)
        prof = table.merge(labels[["image_id", "source_folder"]], on="image_id")
        for c in ("orig_rows", "orig_cols", "ctr", "lung_frac"):   # may arrive as text when some images have no value
            if c in prof:
                prof[c] = pd.to_numeric(prof[c], errors="coerce")
        agg = {"n_images": ("image_id", "size"), "n_pa": ("view", lambda v: int((v == "PA").sum())),
               "n_ap": ("view", lambda v: int((v == "AP").sum())), "n_view_unknown": ("view", lambda v: int((v == "unknown").sum())),
               "median_orig_rows": ("orig_rows", "median"), "median_orig_cols": ("orig_cols", "median"),
               "ctr_median": ("ctr", "median"), "lung_frac_median": ("lung_frac", "median"),
               "n_dicom": ("source_format", lambda v: int((v == "dicom").sum()))}
        if "Manufacturer" in prof:
            agg["n_manufacturers"] = ("Manufacturer", "nunique")
        tables["L6_folder_profile"] = prof.groupby("source_folder").agg(**agg).reset_index()

    # ---- L3 delta-AUROC and the full decision rule (black fill, as in Step 8)
    pos = rows["pos"].to_numpy()
    lab_r = labels.set_index("image_id").loc[rows["image_id"]]
    pat_r = rows["patient_id"].to_numpy()
    res = []
    for m, store in stores.items():
        base3 = store.get(BASELINE_KEY, pos)
        for f in TARGET_COLS:
            col = na.COL[f]
            ok = lab_r[f].notna().to_numpy()
            y = lab_r[f].to_numpy()[ok].astype(bool)
            enough = y.sum() >= args.min_per_class and (~y).sum() >= args.min_per_class
            base = base3[ok, col]
            pt = pat_r[ok]
            for fam, conds in (("B", na.FAMILY_B), ("D", na.FAMILY_D)):
                for c in conds:
                    fkey = f if fam == "B" else ""
                    masked = store.get(("black", c, fkey, 0), pos)[ok, col]
                    d = masked - base
                    w = wilcoxon_paired(d, pt)
                    row = dict(model=m, finding=f, condition=c, family=fam, n_images=int(ok.sum()), n_pos=int(y.sum()),
                               median_dp_abs=float(np.median(np.abs(d))), mean_dp_abs=float(np.abs(d).mean()),
                               p_dp_raw=w["p"], auroc_base=np.nan, auroc_masked=np.nan, delta_auroc=np.nan,
                               p_auc_raw=np.nan)
                    if enough:
                        t = delong_paired(y, base, masked, groups=pt)
                        row.update(auroc_base=t["auc1"], auroc_masked=t["auc2"], delta_auroc=t["diff"], p_auc_raw=t["p"])
                    res.append(row)
            for c in na.FAMILY_D:                                      # family N: against the area-matched control
                places = store.placements("black", f"area_control_{c}", "")
                if not places:
                    continue
                masked = store.get(("black", c, "", 0), pos)[ok, col]
                ctrl = [store.get(("black", f"area_control_{c}", "", q), pos)[ok, col] for q in places]
                d = np.abs(masked - base) - np.mean([np.abs(x - base) for x in ctrl], axis=0)
                w = wilcoxon_paired(d, pt)
                row = dict(model=m, finding=f, condition=f"{c}_vs_area_control", base_condition=c, family="N",
                           n_images=int(ok.sum()), n_pos=int(y.sum()), mean_dp_abs=float(d.mean()),
                           median_dp_abs=float(np.median(d)), p_dp_raw=w["p"], delta_auroc=np.nan, p_auc_raw=np.nan)
                if enough:
                    t = delong_vs_controls(y, masked, ctrl, groups=pt)
                    row.update(delta_auroc=-t["diff"], p_auc_raw=t["p"])
                res.append(row)
    res = pd.DataFrame(res)
    res["p_dp_holm"], res["p_auc_holm"] = np.nan, np.nan
    for fam in res["family"].unique():
        i = res.index[res["family"] == fam]
        res.loc[i, "p_dp_holm"] = holm_adjust(res.loc[i, "p_dp_raw"].to_numpy())
        res.loc[i, "p_auc_holm"] = holm_adjust(res.loc[i, "p_auc_raw"].to_numpy())
    tables["L3_paired_tests_with_auroc"] = res

    g_path = work / "results" / "nigeria_gradcam_per_image.csv"
    g_nig = pd.read_csv(g_path) if g_path.exists() else None
    e_out = {}
    if g_nig is not None:
        g = g_nig.merge(labels.melt(id_vars="image_id", value_vars=TARGET_COLS, var_name="finding", value_name="label"),
                        on=["image_id", "finding"], how="left")
        g = g[g["label"] == 1]
        e_out = {k: float(v["E_outside"].median()) for k, v in g.groupby(["model", "finding"]) if len(v) >= 5}
    ctrl = res[res["family"] == "N"].set_index(["model", "finding", "base_condition"]) if (res["family"] == "N").any() else None
    nd = nih_dec.set_index(["model", "finding", "condition"]) if nih_dec is not None else None
    dec = []
    for r in res[res["family"] == "D"].itertuples(index=False):
        c = ctrl.loc[(r.model, r.finding, r.condition)] if ctrl is not None and (r.model, r.finding, r.condition) in ctrl.index else None
        b_dp = None if c is None else bool(c["p_dp_holm"] < args.alpha and c["mean_dp_abs"] > 0)
        b_auc = None if c is None or c["delta_auroc"] != c["delta_auroc"] else bool(c["p_auc_holm"] < args.alpha and c["delta_auroc"] > 0)
        d = shortcut_decision(r.p_dp_holm, r.p_auc_holm, r.median_dp_abs, r.delta_auroc, e_out.get((r.model, r.finding)),
                              args.alpha, args.dp_min, args.auc_min, b_dp, b_auc)
        row = dict(model=r.model, finding=r.finding, condition=r.condition, median_dp_abs=r.median_dp_abs,
                   delta_auroc=r.delta_auroc, p_dp_holm=r.p_dp_holm, p_auc_holm=r.p_auc_holm,
                   exceeds_control_dp=b_dp, exceeds_control_auc=b_auc,
                   auroc_arm_evaluated=bool(r.delta_auroc == r.delta_auroc), **d)
        if nd is not None and (r.model, r.finding, r.condition) in nd.index:
            row["nih_decision"] = nd.loc[(r.model, r.finding, r.condition), "decision"]
            row["nih_flagged"] = bool(nd.loc[(r.model, r.finding, r.condition), "flagged"])
            row["same_flag_as_nih"] = row["nih_flagged"] == bool(d["flagged"])
        dec.append(row)
    tables["L4_decision_rule_full"] = pd.DataFrame(dec)

    # ---- L5 Grad-CAM in truly positive / negative images
    if g_nig is not None:
        gg = g_nig.merge(labels.melt(id_vars="image_id", value_vars=TARGET_COLS, var_name="finding", value_name="label"),
                         on=["image_id", "finding"], how="left")
        gg = gg[gg["label"].notna() & ~gg["cam_zero"].astype(bool)]
        rows5, comp = [], []
        for (m, f), d in gg.groupby(["model", "finding"]):
            for lab_v, name in ((1, "positives"), (0, "negatives")):
                p = d[d["label"] == lab_v]
                if len(p) >= 2:
                    rows5.append(dict(model=m, finding=f, sample=name, n_images=len(p),
                                      **{f"{k}_median": float(p[k].median()) for k in na.MEASURES}))
            if g_nih is not None:
                ref = g_nih[(g_nih["model"] == m) & (g_nih["finding"] == f) & (g_nih["label"] == 1) & ~g_nih["cam_zero"].astype(bool)]
                p = d[d["label"] == 1]
                for k in na.MEASURES:
                    if len(p) >= 5 and len(ref) >= 5:
                        t = mannwhitney_independent(p[k].to_numpy(float), p["patient_id"].to_numpy(),
                                                    ref[k].to_numpy(float), ref["patient_id"].to_numpy())
                        comp.append(dict(model=m, finding=f, measure=k, n_nigeria_pos=t["n1"], n_nih_pos=t["n2"],
                                         median_nigeria=t["median1"], median_nih=t["median2"], p_raw=t["p"],
                                         prob_superiority=t["prob_superiority"]))
        tables["L5_gradcam_by_true_label"] = pd.DataFrame(rows5)
        if comp:
            comp = pd.DataFrame(comp)
            comp["p_holm"] = holm_adjust(comp["p_raw"].to_numpy())
            tables["L5b_gradcam_positives_nih_vs_nigeria"] = comp

    for n_, df in tables.items():
        df.to_csv(out_t / f"{n_}.csv", index=False)
    with pd.ExcelWriter(work / "report" / "nigeria_labeled_tables.xlsx") as xw:
        for n_, df in tables.items():
            df.to_excel(xw, sheet_name=n_[:31], index=False)

    # ---- figure: AUROC Nigeria vs NIH
    d = l2[l2["auroc"].notna()] if "auroc" in l2 else l2
    if len(d):
        fig, axes = plt.subplots(1, len(args.weights), figsize=(4.2 * len(args.weights), 3.4), sharey=True, squeeze=False)
        for ax, m in zip(axes[0], args.weights):
            x = d[d["model"] == m].reset_index(drop=True)
            y_ = np.arange(len(x))[::-1]
            ax.errorbar(x["auroc"], y_ + 0.12, xerr=err(x["auroc"], x["auroc_lo"], x["auroc_hi"]), fmt="o", color=BLUE,
                        ms=6, lw=1.6, capsize=0, label=f"{SITE} (95% CI)")
            if "nih_auroc" in x:
                ax.errorbar(x["nih_auroc"], y_ - 0.12, xerr=err(x["nih_auroc"], x["nih_auroc_lo"], x["nih_auroc_hi"]),
                            fmt="D", color=ORANGE, ms=5, lw=1.4, capsize=0, label="NIH test set (95% CI)")
            ax.axvline(0.5, color="#999999", lw=0.8, ls="--")
            ax.set_yticks(y_)
            ax.set_yticklabels([NICE[f] + ("" if r else " (few cases)") for f, r in zip(x["finding"], x["reportable"])],
                               fontsize=8)
            ax.set_xlim(0.2, 1.0)
            ax.set_xlabel("AUROC", fontsize=8, color="#666666")
            ax.set_title(MODEL_NAME.get(m, m), fontsize=10, loc="left")
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.tick_params(labelsize=8)
        axes[0, 0].legend(fontsize=7, frameon=False, loc="lower left")
        fig.tight_layout()
        fig.savefig(out_f / "FL1_auroc_nigeria_vs_nih.png", dpi=200)
        plt.close(fig)

    notrep = l2[~l2["reportable"]]
    lines = [f"# {SITE} images: labeled results (generated)", "",
             f"{rep['images_with_any_label']} of {rep['images']} images labeled.", "",
             tables["L1_label_counts"].to_string(index=False), "",
             f"{int(l2['reportable'].sum())} of {len(l2)} model x finding AUROC results have at least {args.min_per_class} "
             "positives and negatives and may be reported; the rest are exploratory only." if len(l2) else ""]
    if len(notrep):
        lines.append("Not reportable (too few cases): " + ", ".join(sorted({NICE[f] for f in notrep['finding']})))
    (work / "report" / "nigeria_labeled_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {len(tables)} tables to {out_t}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
