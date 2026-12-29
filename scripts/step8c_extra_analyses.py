"""Step 8c: target-versus-random contrast, view-standardised masking, fill robustness, retained discrimination,
Grad-CAM-versus-masking link. Everything comes from the saved masking scores (no model is run).

Usage:
    python scripts/step8c_extra_analyses.py                       # full run, 1000 bootstrap resamples
    python scripts/step8c_extra_analyses.py --boot 200            # faster (about 1 minute per model)
    python scripts/step8c_extra_analyses.py --masking-dir masking_trial --boot 50

Writes to <work>/results:
    target_vs_random_auroc.csv         hiding the target minus hiding a random area of the same size (dP and AUROC),
                                       for all views / PA / AP / view-standardised
    masking_standardised.csv           masking effects on the view-standardised AUROC
    fill_robustness_effects.csv        anatomical conditions under black / mean-grey / blur (same 8,013 images)
    fill_robustness_contrasts.csv      target minus random under each fill
    fill_robustness_agreement.csv      does each fill give the same conclusion as black fill?
    retained_discrimination.csv        (AUROC_masked - 0.5) / (AUROC_base - 0.5), flagged when the baseline is near 0.5
    gradcam_masking_link.csv           Spearman correlation: Grad-CAM enrichment versus score drop when the region is hidden
The non-anatomical conditions and their area-matched controls were only run with black fill, so their robustness to
the fill cannot be checked here.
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
from shortcut_cxr.extra_analyses import (  # noqa: E402
    fill_robustness_tables, gradcam_masking_table, retained_discrimination_table, standardised_masking_table,
    target_vs_random_table)
from shortcut_cxr.masking_summary import ScoreStore  # noqa: E402
from shortcut_cxr.metrics import patient_weights  # noqa: E402

COLS = {name: i for i, name in enumerate(TARGET_COLS)}


def load_store(mdir: Path, model: str):
    """ScoreStore with every available phase, plus the image positions of the fill subset (or None)."""
    store, fills_pos = ScoreStore(), None
    for phase in ("main", "fills", "controls"):
        f = mdir / f"{phase}_{model}.npz"
        if f.exists():
            with np.load(f) as z:
                pos = z["pos"].copy()
                store.add_phase(pos, z["scores"], pd.read_csv(mdir / f"passes_{phase}.csv", keep_default_na=False))
            if phase == "fills":
                fills_pos = pos
    return store, fills_pos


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
    print(f"=== Step 8c: extra analyses on {len(rows)} images, {args.boot} patient-level bootstrap resamples ===")
    W = patient_weights(rows["patient_id"].to_numpy(), args.boot, cfg["seed"])
    gc_file = out_dir / "gradcam_per_image.csv"
    per_image = pd.read_csv(gc_file) if gc_file.exists() else None

    tabs = {k: [] for k in ("tvr", "std", "f_eff", "f_con", "f_agr", "ret", "link")}
    for model in args.weights:
        store, fills_pos = load_store(mdir, model)
        kw = dict(baseline_key=BASELINE_KEY, min_per_class=args.min_per_class)
        tabs["tvr"].append(target_vs_random_table(model, rows, store, W, COLS, **kw))
        tabs["std"].append(standardised_masking_table(model, rows, store, W, COLS, **kw))
        if fills_pos is not None:
            eff, con, agr = fill_robustness_tables(model, rows, store, W, COLS, fills_pos, **kw)
            tabs["f_eff"].append(eff), tabs["f_con"].append(con), tabs["f_agr"].append(agr)
        tabs["ret"].append(retained_discrimination_table(model, rows, store, W, COLS, **kw))
        if per_image is not None:
            tabs["link"].append(gradcam_masking_table(model, rows, store, W, COLS, per_image, baseline_key=BASELINE_KEY))
        print(f"[{model}] done", flush=True)

    names = dict(tvr="target_vs_random_auroc", std="masking_standardised", f_eff="fill_robustness_effects",
                 f_con="fill_robustness_contrasts", f_agr="fill_robustness_agreement", ret="retained_discrimination",
                 link="gradcam_masking_link")
    out = {}
    for k, lst in tabs.items():
        if lst:
            out[k] = pd.concat(lst, ignore_index=True)
            out[k].to_csv(out_dir / f"{names[k]}.csv", index=False)

    def ci(r, k):
        return f"{r[k + '_est']:+.3f} ({r[k + '_lo']:+.3f}, {r[k + '_hi']:+.3f})"
    if "tvr" in out:
        print("\nTarget minus random-area control (positive = hiding the target matters more). Black fill.")
        for r in out["tvr"][out["tvr"].view_subset.isin(["all", "view_standardised"])].itertuples():
            r = r._asdict()
            print(f"  {r['model']:<9} {r['finding']:<24} {r['view_subset']:<17} dP {ci(r, 'dP_contrast')}   "
                  f"AUROC loss {ci(r, 'auroc_loss_contrast')}")
    if "f_agr" in out:
        a = out["f_agr"]
        print("\nFill robustness of the target-versus-random conclusion (same images as black fill):")
        print(a.groupby("fill")[["probability_same_conclusion", "auroc_same_conclusion"]].agg(
            lambda s: f"{int(s.fillna(False).sum())}/{int(s.notna().sum())} agree").to_string())
    if "link" in out:
        print("\nGrad-CAM enrichment versus score drop on positive images (Spearman, 95% CI):")
        for r in out["link"].itertuples():
            r = r._asdict()
            print(f"  {r['model']:<9} {r['finding']:<24} {r['region']:<20} {ci(r, 'spearman')}  (n={r['n_positive_images']})")
    print("\nSaved:", ", ".join(f"{names[k]}.csv" for k in out), "in", out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
