"""Step 8: hypothesis tests on the saved masking scores (Section 3.11).

Usage:
    python scripts/step8_statistics.py                       # full run (reads <work>/masking)
    python scripts/step8_statistics.py --masking-dir masking_trial

Writes to <work>/results:
    stats_paired_tests.csv   one row per model x finding x condition, with Holm-adjusted p-values
    stats_decision_rule.csv  the operational decision rule for every non-anatomical condition (H04)
    stats_config.json        the exact settings used

Families (Holm applied separately inside each, and separately for the probability test and the AUROC test):
    B  H02  target_masked, target_only, cross_masked      x finding x model
    D  H04  border, corners, marker_text, nonanatomical   x finding x model
    S  (secondary) target_masked versus the area-matched random control: |dP| (Wilcoxon on patient means) and the
       AUROC lost (patient-clustered DeLong against the mean of the random placements; delta_auroc > 0 = hiding the
       target loses MORE AUROC than hiding a random area of the same size)
    N  each non-anatomical condition against an area-matched RANDOM mask of the same size (Step 6 phase "controls"):
       |dP| difference (Wilcoxon on patient means) and AUROC difference against the mean of the control placements
       (patient-clustered DeLong). The decision rule requires a condition to beat its control.
Families A (H01) and C (H03) compare NIH with the Nigerian cohort and are run in Step 10.
Cardiomegaly is also analysed on PA images only (subset 'PA'): reported, but outside the Holm families.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from shortcut_cxr.config import load_config  # noqa: E402
from shortcut_cxr.experiments import BASELINE_KEY, TARGET_COLS  # noqa: E402
from shortcut_cxr.masking_summary import ScoreStore  # noqa: E402
from shortcut_cxr.stats import (  # noqa: E402
    delong_paired, delong_vs_controls, holm_adjust, shortcut_decision, wilcoxon_paired)

FAMILY_B = ["target_masked", "target_only", "cross_masked"]          # keyed by finding
FAMILY_D = ["border", "corners", "marker_text", "nonanatomical"]     # not finding-specific
COL = {name: i for i, name in enumerate(TARGET_COLS)}
P_FLOOR = 1e-300          # smallest p-value reported; stored as 1e-300 and shown as "<1e-300"


def fmt_p(p) -> str:
    return "" if p != p else ("<1e-300" if p <= P_FLOOR else f"{p:.3g}")


def load_store(mdir: Path, model: str) -> ScoreStore:
    store = ScoreStore()
    for phase in ("main", "fills", "controls"):
        f = mdir / f"{phase}_{model}.npz"
        if f.exists():
            with np.load(f) as z:
                store.add_phase(z["pos"], z["scores"], pd.read_csv(mdir / f"passes_{phase}.csv", keep_default_na=False))
    return store


def paired_row(model, finding, condition, family, subset, y, base, masked, patients, min_per_class):
    row = dict(model=model, finding=finding, condition=condition, family=family, subset=subset,
               n_images=int(len(y)), n_pos=int(y.sum()))
    d = masked - base
    row.update(median_dp_signed=float(np.median(d)), median_dp_abs=float(np.median(np.abs(d))),
               mean_dp_signed=float(d.mean()), mean_dp_abs=float(np.abs(d).mean()))
    w = wilcoxon_paired(d, patients)
    row.update(n_patients=w["n_patients"], wilcoxon_stat=w["statistic"], rank_biserial_dp=w["rank_biserial"],
               p_dp_raw=w["p"])
    if y.sum() >= min_per_class and (~y).sum() >= min_per_class:
        t = delong_paired(y, base, masked, groups=patients)
        row.update(auroc_base=t["auc1"], auroc_masked=t["auc2"], delta_auroc=t["diff"], delta_auroc_se=t["se"],
                   delong_z=t["z"], p_auc_raw=t["p"])
    else:
        row.update(auroc_base=np.nan, auroc_masked=np.nan, delta_auroc=np.nan, delta_auroc_se=np.nan,
                   delong_z=np.nan, p_auc_raw=np.nan)
    return row


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", nargs="+", default=["chex", "pc", "mimic_ch"])
    ap.add_argument("--masking-dir", default="masking")
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--min-per-class", type=int, default=20)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--dp-min", type=float, default=0.10, help="decision rule: median |dP| threshold")
    ap.add_argument("--auc-min", type=float, default=0.05, help="decision rule: AUROC reduction threshold")
    args = ap.parse_args(argv)

    cfg = load_config(ROOT, dataset="nih_cxr14")
    work_dir = Path(args.work_dir) if args.work_dir else Path(cfg["paths"]["work_dir"])
    mdir, out_dir = work_dir / args.masking_dir, work_dir / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_all = pd.read_csv(mdir / "rows.csv")

    results = []
    for model in args.weights:
        store = load_store(mdir, model)
        for subset in ("all", "PA"):
            sub = rows_all if subset == "all" else rows_all[rows_all["view"] == "PA"]
            pos, patients = sub["pos"].to_numpy(), sub["patient_id"].to_numpy()
            base3 = store.get(BASELINE_KEY, pos)
            for finding in TARGET_COLS:
                if subset == "PA" and finding != "cardiomegaly":
                    continue
                y, col = sub[finding].to_numpy().astype(bool), COL[finding]
                base = base3[:, col]
                plan = [(c, finding, "B") for c in FAMILY_B] + [(c, "", "D") for c in FAMILY_D]
                for cond, fkey, fam in plan:
                    masked = store.get(("black", cond, fkey, 0), pos)[:, col]
                    results.append(paired_row(model, finding, cond, fam, subset, y, base, masked, patients,
                                              args.min_per_class))
                # secondary: does hiding the target change the probability more than hiding a same-sized random area?
                places = store.placements("black", "random_area_matched", finding)
                if places:
                    rnd = np.mean([np.abs(store.get(("black", "random_area_matched", finding, p), pos)[:, col] - base)
                                   for p in places], axis=0)
                    tgt = np.abs(store.get(("black", "target_masked", finding, 0), pos)[:, col] - base)
                    w = wilcoxon_paired(tgt - rnd, patients)
                    srow = dict(model=model, finding=finding, condition="target_masked_minus_random",
                                family="S", subset=subset, n_images=int(len(y)), n_pos=int(y.sum()),
                                median_dp_abs=float(np.median(tgt - rnd)), mean_dp_abs=float((tgt - rnd).mean()),
                                n_patients=w["n_patients"], wilcoxon_stat=w["statistic"],
                                rank_biserial_dp=w["rank_biserial"], p_dp_raw=w["p"])
                    # AUROC contrast: AUROC lost by hiding the target minus AUROC lost by hiding a random area
                    # (patient-clustered DeLong against the mean of the random placements)
                    if y.sum() >= args.min_per_class and (~y).sum() >= args.min_per_class:
                        rscores = [store.get(("black", "random_area_matched", finding, q), pos)[:, col] for q in places]
                        tscore = store.get(("black", "target_masked", finding, 0), pos)[:, col]
                        t = delong_vs_controls(y, tscore, rscores, groups=patients)
                        srow.update(auroc_target_masked=t["auc1"], auroc_random_mean=t["auc2"],
                                    delta_auroc=-t["diff"], delta_auroc_se=t["se"], delong_z=-t["z"], p_auc_raw=t["p"])
                    else:
                        srow.update(auroc_target_masked=np.nan, auroc_random_mean=np.nan, delta_auroc=np.nan,
                                    delta_auroc_se=np.nan, delong_z=np.nan, p_auc_raw=np.nan)
                    results.append(srow)
                # family N: each non-anatomical condition against an area-matched random mask of the same size
                for cond in FAMILY_D:
                    cname = f"area_control_{cond}"
                    places = store.placements("black", cname, "")
                    if not places:
                        continue
                    masked = store.get(("black", cond, "", 0), pos)[:, col]
                    ctrl = [store.get(("black", cname, "", q), pos)[:, col] for q in places]
                    d_cond = np.abs(masked - base)
                    d_ctrl = np.mean([np.abs(c - base) for c in ctrl], axis=0)
                    w = wilcoxon_paired(d_cond - d_ctrl, patients)
                    row = dict(model=model, finding=finding, condition=f"{cond}_vs_area_control", base_condition=cond,
                               family="N", subset=subset, n_images=int(len(y)), n_pos=int(y.sum()),
                               n_control_placements=len(places),
                               mean_dp_abs_cond=float(d_cond.mean()), mean_dp_abs_control=float(d_ctrl.mean()),
                               median_dp_abs=float(np.median(d_cond - d_ctrl)),
                               mean_dp_abs=float((d_cond - d_ctrl).mean()),
                               n_patients=w["n_patients"], wilcoxon_stat=w["statistic"],
                               rank_biserial_dp=w["rank_biserial"], p_dp_raw=w["p"])
                    if y.sum() >= args.min_per_class and (~y).sum() >= args.min_per_class:
                        t = delong_vs_controls(y, masked, ctrl, groups=patients)
                        row.update(auroc_cond=t["auc1"], auroc_control=t["auc2"], delta_auroc=-t["diff"],
                                   delta_auroc_se=t["se"], delong_z=-t["z"], p_auc_raw=t["p"])
                    else:
                        row.update(auroc_cond=np.nan, auroc_control=np.nan, delta_auroc=np.nan,
                                   delta_auroc_se=np.nan, delong_z=np.nan, p_auc_raw=np.nan)
                    results.append(row)
        print(f"[{model}] tests done", flush=True)

    res = pd.DataFrame(results)
    res["p_dp_holm"], res["p_auc_holm"] = np.nan, np.nan
    for fam in ("B", "D", "S", "N"):
        idx = res.index[(res["family"] == fam) & (res["subset"] == "all")]
        res.loc[idx, "p_dp_holm"] = holm_adjust(res.loc[idx, "p_dp_raw"].to_numpy())
        res.loc[idx, "p_auc_holm"] = holm_adjust(res.loc[idx, "p_auc_raw"].to_numpy())
    # an exact 0.0 is floating-point underflow (the true p-value is below about 1e-300): report it as "<1e-300"
    for col in ("p_dp_raw", "p_auc_raw", "p_dp_holm", "p_auc_holm"):
        res[col] = res[col].clip(lower=P_FLOOR)
    res["sig_dp_holm"] = res["p_dp_holm"] < args.alpha
    res["sig_auc_holm"] = res["p_auc_holm"] < args.alpha

    # ---- decision rule for the non-anatomical conditions (H04), Grad-CAM as corroboration
    e_out = {}
    gc = out_dir / "gradcam_per_image.csv"
    if gc.exists():
        g = pd.read_csv(gc, usecols=["model", "finding", "label", "E_outside"])
        g = g[g["label"] == 1]
        e_out = g.groupby(["model", "finding"])["E_outside"].median().to_dict()
    dec = []
    n_rows = res[(res["family"] == "N") & (res["subset"] == "all")]
    ctrl = n_rows.set_index(["model", "finding", "base_condition"]) if len(n_rows) else None
    for r in res[(res["family"] == "D") & (res["subset"] == "all")].itertuples(index=False):
        key = (r.model, r.finding, r.condition)
        c = ctrl.loc[key] if ctrl is not None and key in ctrl.index else None
        if c is not None:
            beats_dp = bool(c["p_dp_holm"] < args.alpha and c["mean_dp_abs"] > 0)
            beats_auc = bool(c["p_auc_holm"] < args.alpha and c["delta_auroc"] > 0)
        else:
            beats_dp = beats_auc = None
        d = shortcut_decision(r.p_dp_holm, r.p_auc_holm, r.median_dp_abs, r.delta_auroc,
                              e_out.get((r.model, r.finding)), args.alpha, args.dp_min, args.auc_min,
                              beats_dp, beats_auc)
        dec.append(dict(model=r.model, finding=r.finding, condition=r.condition, median_dp_abs=r.median_dp_abs,
                        delta_auroc=r.delta_auroc, p_dp_holm=r.p_dp_holm, p_auc_holm=r.p_auc_holm,
                        mean_dp_abs_condition=(c["mean_dp_abs_cond"] if c is not None else np.nan),
                        mean_dp_abs_control=(c["mean_dp_abs_control"] if c is not None else np.nan),
                        p_dp_holm_vs_control=(c["p_dp_holm"] if c is not None else np.nan),
                        p_auc_holm_vs_control=(c["p_auc_holm"] if c is not None else np.nan),
                        exceeds_control_dp=beats_dp, exceeds_control_auc=beats_auc,
                        median_E_outside_positives=e_out.get((r.model, r.finding), np.nan), **d))
    dec = pd.DataFrame(dec)

    res.to_csv(out_dir / "stats_paired_tests.csv", index=False)
    dec.to_csv(out_dir / "stats_decision_rule.csv", index=False)
    (out_dir / "stats_config.json").write_text(json.dumps(
        dict(args=vars(args), families={"B": FAMILY_B, "D": FAMILY_D, "S": "target_masked minus random",
                                        "N": "non-anatomical condition minus area-matched random control"},
             tests=dict(p_value_floor=P_FLOOR, auroc="patient-clustered DeLong (paired)", probability="Wilcoxon signed-rank on patient means",
                        multiplicity="Holm within family, separately for the two test types"),
             gradcam_used=bool(e_out)), indent=2, default=str))

    main_tbl = res[(res["subset"] == "all") & (res["family"].isin(["B", "D"]))]
    print(f"\nPaired tests (Holm-adjusted p; * = below {args.alpha}) | {len(main_tbl)} tests")
    show = main_tbl.assign(
        dAUROC=lambda d: d["delta_auroc"].map("{:+.3f}".format),
        pAUC=lambda d: [f"{fmt_p(p)}{'*' if s else ''}" for p, s in zip(d["p_auc_holm"], d["sig_auc_holm"])],
        medAbsDP=lambda d: d["median_dp_abs"].map("{:.3f}".format),
        pDP=lambda d: [f"{fmt_p(p)}{'*' if s else ''}" for p, s in zip(d["p_dp_holm"], d["sig_dp_holm"])])
    print(show[["model", "finding", "condition", "medAbsDP", "pDP", "dAUROC", "pAUC"]].to_string(index=False))
    if len(dec):
        print("\nDecision rule on non-anatomical masking (Section 3.11): conditions flagged out of 4")
        print("WITHOUT the area-matched control (probability or AUROC effect large and significant):")
        print(dec.groupby(["model", "finding"])["flagged_uncontrolled"].sum().unstack().to_string())
        if dec["exceeds_control_dp"].notna().any():
            print("\nWITH the control (the effect must also be larger than hiding an equally large random area):")
            print(dec.groupby(["model", "finding"])["flagged"].sum().unstack().to_string())
        else:
            print("\n(no area-matched controls found in masking/: run Step 6 phase 'controls')")
    print("\nSaved:", out_dir / "stats_paired_tests.csv", "|", out_dir / "stats_decision_rule.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
