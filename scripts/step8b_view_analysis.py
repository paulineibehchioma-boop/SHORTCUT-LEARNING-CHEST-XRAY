"""Step 8b: PA versus AP view analysis, from the saved masking scores (no model is run).

Usage:
    python scripts/step8b_view_analysis.py                    # full run (reads <work>/masking)
    python scripts/step8b_view_analysis.py --masking-dir masking_trial --boot 100

Writes to <work>/results:
    view_alone.csv                 does the view alone predict each finding?
    view_baseline.csv              AUROC pooled / PA / AP, AP-minus-PA, view-standardised AUROC
    view_signal_in_scores.csv      how well each model's score predicts "AP" (all / without / with the finding)
    view_masking.csv               mean |dP| and AUROC loss for every condition, by view, with AP-minus-PA
    view_nonanatomical_excess.csv  non-anatomical condition minus its area-matched control, by view
    view_gradcam.csv               Grad-CAM enrichment on positive images by view (if Step 7 has run)
Cardiomegaly is primary on PA images; the other findings are primary on all views (column analysis_role).
PA/AP comparisons are exploratory: they are descriptive intervals, not hypothesis tests.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from shortcut_cxr.config import load_config  # noqa: E402
from shortcut_cxr.experiments import BASELINE_KEY, TARGET_COLS  # noqa: E402
from shortcut_cxr.masking_summary import ScoreStore  # noqa: E402
from shortcut_cxr.metrics import patient_weights  # noqa: E402
from shortcut_cxr.view_analysis import (  # noqa: E402
    baseline_by_view_table, gradcam_by_view_table, masking_by_view_tables, view_alone_table, view_signal_table)

COLS = {name: i for i, name in enumerate(TARGET_COLS)}


def load_store(mdir: Path, model: str) -> ScoreStore:
    store = ScoreStore()
    for phase in ("main", "fills", "controls"):
        f = mdir / f"{phase}_{model}.npz"
        if f.exists():
            with np.load(f) as z:
                store.add_phase(z["pos"], z["scores"], pd.read_csv(mdir / f"passes_{phase}.csv", keep_default_na=False))
    return store


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", nargs="+", default=["chex", "pc", "mimic_ch"])
    ap.add_argument("--masking-dir", default="masking")
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--min-per-class", type=int, default=20)
    args = ap.parse_args(argv)

    cfg = load_config(ROOT, dataset="nih_cxr14")
    work_dir = Path(args.work_dir) if args.work_dir else Path(cfg["paths"]["work_dir"])
    mdir, out_dir = work_dir / args.masking_dir, work_dir / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = pd.read_csv(mdir / "rows.csv")
    print(f"=== Step 8b: view analysis on {len(rows)} images (PA {int((rows.view == 'PA').sum())}, "
          f"AP {int((rows.view == 'AP').sum())}), {args.boot} patient-level bootstrap resamples ===")
    W = patient_weights(rows["patient_id"].to_numpy(), args.boot, cfg["seed"])

    alone = view_alone_table(rows, W)
    alone.to_csv(out_dir / "view_alone.csv", index=False)
    base_tabs, sig_tabs, eff_tabs, exc_tabs = [], [], [], []
    for model in args.weights:
        store = load_store(mdir, model)
        base3 = store.get(BASELINE_KEY, rows["pos"].to_numpy())
        base_tabs.append(baseline_by_view_table(model, rows, base3, W, COLS))
        sig_tabs.append(view_signal_table(model, rows, base3, W, COLS))
        eff, exc = masking_by_view_tables(model, rows, store, W, COLS, args.min_per_class, BASELINE_KEY)
        eff_tabs.append(eff), exc_tabs.append(exc)
        print(f"[{model}] done", flush=True)
    base, sig = pd.concat(base_tabs, ignore_index=True), pd.concat(sig_tabs, ignore_index=True)
    eff, exc = pd.concat(eff_tabs, ignore_index=True), pd.concat(exc_tabs, ignore_index=True)
    base.to_csv(out_dir / "view_baseline.csv", index=False)
    sig.to_csv(out_dir / "view_signal_in_scores.csv", index=False)
    eff.to_csv(out_dir / "view_masking.csv", index=False)
    exc.to_csv(out_dir / "view_nonanatomical_excess.csv", index=False)
    gc = out_dir / "gradcam_per_image.csv"
    if gc.exists():
        gcv = gradcam_by_view_table(pd.read_csv(gc))
        gcv.to_csv(out_dir / "view_gradcam.csv", index=False)

    f2 = lambda r, k: f"{r[k + '_est']:.3f} ({r[k + '_lo']:.3f}, {r[k + '_hi']:.3f})"  # noqa: E731
    print("\nView alone as a predictor of each finding (no model involved)")
    for r in alone.itertuples():
        print(f"  {r.finding:<24} prevalence PA {100 * r.prevalence_PA:5.2f}%  AP {100 * r.prevalence_AP:5.2f}%   "
              f"AUROC {r.auroc_view_alone:.3f} ({r.auroc_view_alone_lo:.3f}, {r.auroc_view_alone_hi:.3f})")
    print("\nBaseline AUROC: pooled | PA | AP | view-standardised | pooled minus standardised")
    piv = base.pivot_table(index=["finding", "model"], columns="view_subset", values="auroc_est")
    print(piv[["all", "PA", "AP", "view_standardised", "pooled_minus_standardised"]].round(3).to_string())
    print("\nHow well each model's score predicts 'AP' (all images | images without the finding)")
    print(sig[["model", "finding", "auroc_score_predicts_AP_all", "auroc_score_predicts_AP_negatives"]].round(3).to_string(index=False))
    print("\nSaved view_*.csv in", out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
