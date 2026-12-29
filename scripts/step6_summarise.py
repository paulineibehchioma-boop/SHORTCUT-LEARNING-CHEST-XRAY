"""Step 6b: ΔP, ΔAUROC and threshold metrics for every model, finding and condition.

Usage:
    python scripts/step6_summarise.py --boot 1000
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from shortcut_cxr.config import load_config  # noqa: E402
from shortcut_cxr.masking_summary import ScoreStore, load_thresholds, summarise_model  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", nargs="+", default=["chex", "pc", "mimic_ch"])
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--masking-dir", default="masking")
    ap.add_argument("--work-dir", default=None)
    args = ap.parse_args(argv)

    cfg = load_config(ROOT, dataset="nih_cxr14")
    work_dir = Path(args.work_dir) if args.work_dir else Path(cfg["paths"]["work_dir"])
    mdir = work_dir / args.masking_dir
    rows = pd.read_csv(mdir / "rows.csv")
    baseline = pd.read_csv(work_dir / "results" / "baseline_metrics.csv")
    out_dir = work_dir / "results"

    all_summary, all_nf = [], []
    for model in args.weights:
        store = ScoreStore()
        for phase in ("main", "fills"):
            f = mdir / f"{phase}_{model}.npz"
            if f.exists():
                with np.load(f) as z:
                    store.add_phase(z["pos"], z["scores"], pd.read_csv(mdir / f"passes_{phase}.csv", keep_default_na=False))
        thr = load_thresholds(baseline, model)
        print(f"[{model}] thresholds {thr}", flush=True)
        s, nf = summarise_model(model, store, rows, thr, boot=args.boot, seed=cfg["seed"])
        all_summary.append(s)
        all_nf.append(nf)
    summary, nf = pd.concat(all_summary, ignore_index=True), pd.concat(all_nf, ignore_index=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_dir / "masking_summary.csv", index=False)
    nf.to_csv(out_dir / "masking_no_finding.csv", index=False)

    main_tbl = summary[(summary["sample"] == "full_test") & (summary["view_subset"] == "all") & (summary["fill"] == "black")]
    print(f"\nΔAUROC (baseline minus masked; positive = discrimination lost) | black fill | {args.boot} patient bootstraps")
    show = main_tbl.assign(dAUROC=[f"{d:+.3f} ({l:+.3f},{h:+.3f})" for d, l, h in
                                   zip(main_tbl.delta_auroc, main_tbl.delta_auroc_lo, main_tbl.delta_auroc_hi)])
    print(show.pivot_table(index=["finding", "condition"], columns="model", values="dAUROC", aggfunc="first").to_string())
    print("\nMean |ΔP| (absolute probability change)")
    print(main_tbl.pivot_table(index=["finding", "condition"], columns="model", values="dp_abs_mean").round(3).to_string())
    print("\nDerived No Finding under non-anatomical masking (flip rate vs baseline)")
    print(nf.pivot_table(index="condition", columns="model", values="flip_rate").round(3).to_string())
    print("\nSaved:", out_dir / "masking_summary.csv", "|", out_dir / "masking_no_finding.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
