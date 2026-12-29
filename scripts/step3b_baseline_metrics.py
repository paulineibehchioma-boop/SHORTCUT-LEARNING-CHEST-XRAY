"""Step 3b: baseline metrics for every model and finding (Section 3.10).

Usage:
    python scripts/step3b_baseline_metrics.py --boot 1000
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from shortcut_cxr.config import load_config  # noqa: E402
from shortcut_cxr.metrics import (  # noqa: E402
    auc_bootstrap, brier, ece, patient_weights, rates_bootstrap, youden_threshold)
from shortcut_cxr.masking_metrics import no_finding_summary  # noqa: E402
from shortcut_cxr.findings import FINDINGS  # noqa: E402

# (label column, score column, display name, view filter)
TASKS = [
    ("pneumonia_consolidation", "pneumonia_consolidation", "pneumonia_consolidation", None),
    ("pleural_effusion", "pleural_effusion", "pleural_effusion", None),
    ("cardiomegaly", "cardiomegaly", "cardiomegaly_PA (primary)", "PA"),
    ("cardiomegaly", "cardiomegaly", "cardiomegaly_AP", "AP"),
    ("cardiomegaly", "cardiomegaly", "cardiomegaly_all_views", None),
] + [(f, f, f, None) for f in FINDINGS if f not in ("pneumonia_consolidation", "pleural_effusion", "cardiomegaly")]

THREE = list(FINDINGS)      # name kept from the three-finding version; it is the full list of findings


def no_finding_binary(data, model, n_boot, seed):
    """Derived No Finding as a thresholded BINARY call (Sections 3.5.3, 3.8.8, 3.10).

    Predicted No Finding = all three target scores are below their fixed validation (Youden)
    thresholds. No AUROC, ECE or Brier is computed for it. Thresholds use all views, exactly as
    the masking experiments (Step 6) do.
    """
    sub = data[data["passes"]]
    val, test = sub[sub["role"] == "val"], sub[sub["role"] == "test"]
    thr = np.array([youden_threshold(val[t], val[f"score_{t}"]) for t in THREE])
    scores3 = test[[f"score_{t}" for t in THREE]].to_numpy()
    W = patient_weights(test["patient_id"], n_boot, seed)
    out = []
    for name, col in (("no_finding (none flagged)", "no_finding"),
                      ("SUPPLEMENTARY: vs NIH strict normal", "nih_strict_normal")):
        row = no_finding_summary(test[col].to_numpy(), scores3, thr, scores3, W)
        row.pop("flip_rate"), row.pop("flip_rate_lo"), row.pop("flip_rate_hi")   # meaningless at baseline
        out.append(dict(model=model, reference=name, **row,
                        **{f"thr_{t}": float(v) for t, v in zip(THREE, thr)}))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", nargs="+", default=["chex", "pc", "mimic_ch"])
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--min-dice", type=float, default=0.7)
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--dice-table", default=None)
    args = ap.parse_args()

    cfg = load_config(ROOT, dataset="nih_cxr14")
    work_dir = Path(args.work_dir) if args.work_dir else Path(cfg["paths"]["work_dir"])
    index = pd.read_csv(work_dir / "tables" / "nih_eval_index.csv")

    dice_path = Path(args.dice_table) if args.dice_table else work_dir / "tables" / "nih_dice.csv"
    if not dice_path.exists():
        mask_csv = Path(cfg["paths"]["data_root"]) / cfg["dataset"]["chexmask_csv"]
        print("Building the Dice table from CheXmask (one-off, about a minute) ...")
        d = pd.read_csv(mask_csv, usecols=["Image Index", "Dice RCA (Mean)"])
        d.columns = ["image_id", "dice_mean"]
        d.to_csv(dice_path, index=False)
    dice = pd.read_csv(dice_path)
    index = index.merge(dice, on="image_id", how="left")
    index["passes"] = index["dice_mean"] >= args.min_dice

    rows, nf_rows = [], []
    for weights in args.weights:
        preds = pd.read_csv(work_dir / "predictions" / f"nih_{weights}_baseline.csv")
        assert preds["image_id"].tolist() == index["image_id"].tolist(), "prediction order differs from index"
        preds = preds.drop(columns=["image_id", "role"])
        preds = preds.rename(columns={c: f"score_{c}" for c in preds.columns if not c.startswith("p_")})
        data = pd.concat([index, preds], axis=1)
        for subset in ["pass", "all"]:
            sub = data[data["passes"]] if subset == "pass" else data
            for label, score, name, view in TASKS:
                part = sub if view is None else sub[sub["view"] == view]
                val, test = part[part["role"] == "val"], part[part["role"] == "test"]
                sc = f"score_{score}"
                y, s = test[label].to_numpy(), test[sc].to_numpy()
                if y.sum() < 20 or (1 - y).sum() < 20 or val[label].sum() < 10:
                    continue
                W = patient_weights(test["patient_id"], args.boot, cfg["seed"])
                auc, lo, hi = auc_bootstrap(y, s, W)
                thr = youden_threshold(val[label], val[sc])
                (se, se_lo, se_hi), (sp, sp_lo, sp_hi) = rates_bootstrap(y, s, thr, W)
                rows.append(dict(model=weights, subset=subset, finding=name, n_test=len(test), n_pos=int(y.sum()),
                                 prevalence=y.mean(), auroc=auc, auroc_lo=lo, auroc_hi=hi, threshold=thr,
                                 sens=se, sens_lo=se_lo, sens_hi=se_hi, spec=sp, spec_lo=sp_lo, spec_hi=sp_hi,
                                 ece=ece(y, s), brier=brier(y, s), mean_score=s.mean()))
        nf_rows.extend(no_finding_binary(data, weights, args.boot, cfg["seed"]))
        print(f"done: {weights}", flush=True)

    res = pd.DataFrame(rows)
    out_dir = work_dir / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    res.to_csv(out_dir / "baseline_metrics.csv", index=False)
    nf_tbl = pd.DataFrame(nf_rows)
    nf_tbl["balanced_accuracy"] = (nf_tbl["sens"] + nf_tbl["spec"]) / 2
    nf_tbl["all_nf_accuracy"] = nf_tbl["n_nf"] / nf_tbl["n_images"]     # accuracy of calling EVERY image No Finding
    nf_tbl.to_csv(out_dir / "no_finding_binary.csv", index=False)

    main_tbl = res[res["subset"] == "pass"].copy()
    all_auc = res[res["subset"] == "all"].set_index(["model", "finding"])["auroc"]
    main_tbl["auroc_all_images"] = [all_auc.get((m, f), np.nan) for m, f in zip(main_tbl.model, main_tbl.finding)]
    main_tbl["AUROC (95% CI)"] = [f"{a:.3f} ({l:.3f}-{h:.3f})" for a, l, h in zip(main_tbl.auroc, main_tbl.auroc_lo, main_tbl.auroc_hi)]
    show = main_tbl[["finding", "model", "n_pos", "prevalence", "AUROC (95% CI)", "auroc_all_images",
                     "threshold", "sens", "spec", "ece", "brier", "mean_score"]]
    print(f"\nBaseline on NIH test images with CheXmask Dice >= {args.min_dice} ({args.boot} patient-level bootstrap resamples)")
    print(show.sort_values(["finding", "model"]).round(3).to_string(index=False))
    print("\nDerived No Finding (binary call from the three thresholded targets; no AUROC/calibration, Section 3.8.8)")
    show_nf = nf_tbl[["model", "reference", "n_nf", "predicted_nf_rate", "accuracy", "all_nf_accuracy",
                      "balanced_accuracy", "sens", "spec", "precision", "f1"]]
    print(show_nf.round(3).to_string(index=False))
    print("\nSaved:", out_dir / "baseline_metrics.csv", "|", out_dir / "no_finding_binary.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
