"""Step 5b: cardiothoracic-ratio baseline for cardiomegaly, from the stored region masks (Section 3.8.1 / 3.10).

Usage:
    python scripts/step5b_cardiothoracic_ratio.py                     # needs the region cache from Step 5
    python scripts/step5b_cardiothoracic_ratio.py --build-regions     # builds the region cache first if it is missing
                                                                      # (about 8 minutes, CPU, reads the CheXmask file)
Writes <work>/results/cardiothoracic_ratio.csv (one CTR per image) and ctr_baseline.csv:
    * AUROC of the CTR against the NIH cardiomegaly label (all views / PA / AP) with patient-level bootstrap CIs
    * the same subsets for each frozen model, and the paired difference (model minus CTR)
    * mask plausibility: median CTR in positives and negatives, and the share of images outside 0.30-0.90
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from shortcut_cxr.cache import open_cache  # noqa: E402
from shortcut_cxr.conditions import build_region_cache, ok_path, unpack_regions  # noqa: E402
from shortcut_cxr.config import load_config  # noqa: E402
from shortcut_cxr.ctr import PLAUSIBLE, cardiothoracic_ratio  # noqa: E402
from shortcut_cxr.experiments import BASELINE_KEY, TARGET_COLS  # noqa: E402
from shortcut_cxr.masking_summary import ScoreStore  # noqa: E402
from shortcut_cxr.metrics import patient_weights  # noqa: E402
from shortcut_cxr.view_analysis import auc_boots, auc_point, est  # noqa: E402


def ctr_table(rows: pd.DataFrame, regions, chunk: int = 2048) -> pd.DataFrame:
    pos = rows["pos"].to_numpy()
    vals = np.empty(len(pos))
    for a in range(0, len(pos), chunk):
        regs = unpack_regions(np.asarray(regions[pos[a:a + chunk]]))
        vals[a:a + chunk] = cardiothoracic_ratio(regs["cardiac"], regs["lung"])
    return pd.DataFrame({"pos": pos, "image_id": rows["image_id"].to_numpy(), "patient_id": rows["patient_id"].to_numpy(),
                         "view": rows["view"].to_numpy(), "cardiomegaly": rows["cardiomegaly"].to_numpy(), "ctr": vals})


def baseline_table(t: pd.DataFrame, W: np.ndarray, model_scores: dict) -> pd.DataFrame:
    """AUROC of the CTR and of each model on the same images, by view, with the paired difference."""
    ap = (t["view"] == "AP").to_numpy()
    subs = {"all": np.ones(len(t), bool), "PA": ~ap, "AP": ap}
    y, ctr = t["cardiomegaly"].astype(bool).to_numpy(), t["ctr"].to_numpy()
    ok = ~np.isnan(ctr)
    out = []
    for name, sel in subs.items():
        s = sel & ok
        c_b, c_pt = auc_boots(y[s], ctr[s], W[:, s]), auc_point(y[s], ctr[s])
        out.append(dict(score="CTR (heart width / lung width)", view_subset=name, n_images=int(s.sum()), n_pos=int(y[s].sum()),
                        **{f"auroc_{k}": v for k, v in est(c_pt, c_b).items()}, diff_vs_ctr_est=np.nan,
                        diff_vs_ctr_lo=np.nan, diff_vs_ctr_hi=np.nan))
        for model, sc in model_scores.items():
            m_b, m_pt = auc_boots(y[s], sc[s], W[:, s]), auc_point(y[s], sc[s])
            out.append(dict(score=f"model {model}", view_subset=name, n_images=int(s.sum()), n_pos=int(y[s].sum()),
                            **{f"auroc_{k}": v for k, v in est(m_pt, m_b).items()},
                            **{f"diff_vs_ctr_{k}": v for k, v in est(m_pt - c_pt, m_b - c_b).items()}))
    return pd.DataFrame(out)


def plausibility(t: pd.DataFrame) -> pd.DataFrame:
    out = []
    for name, sel in (("all", np.ones(len(t), bool)), ("PA", (t["view"] == "PA").to_numpy()),
                      ("AP", (t["view"] == "AP").to_numpy())):
        for lab, m in (("positive", t["cardiomegaly"] == 1), ("negative", t["cardiomegaly"] == 0)):
            v = t.loc[sel & m.to_numpy(), "ctr"]
            out.append(dict(view_subset=name, label=lab, n=int(len(v)), ctr_median=float(v.median()),
                            ctr_q25=float(v.quantile(0.25)), ctr_q75=float(v.quantile(0.75)),
                            share_missing=float(v.isna().mean()),
                            share_implausible=float(((v < PLAUSIBLE[0]) | (v > PLAUSIBLE[1])).mean())))
    return pd.DataFrame(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", nargs="+", default=["chex", "pc", "mimic_ch"])
    ap.add_argument("--masking-dir", default="masking")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--min-dice", type=float, default=0.7)
    ap.add_argument("--build-regions", action="store_true")
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--mask-csv", default=None)
    args = ap.parse_args(argv)

    cfg = load_config(ROOT, dataset="nih_cxr14")
    work_dir = Path(args.work_dir) if args.work_dir else Path(cfg["paths"]["work_dir"])
    cache_dir = Path(args.cache_dir) if args.cache_dir else (
        Path("/kaggle/temp") if (Path("/kaggle/temp") / "regions_224_packed.npy").exists() else work_dir / "cache")
    out_dir, mdir = work_dir / "results", work_dir / args.masking_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    region_file = cache_dir / "regions_224_packed.npy"
    rows = pd.read_csv(mdir / "rows.csv")

    if not region_file.exists() or not ok_path(region_file).exists():
        if not args.build_regions:
            print(f"No region cache at {region_file}. Run Step 5, or add --build-regions (about 8 minutes).")
            return 1
        cache_dir.mkdir(parents=True, exist_ok=True)
        mask_csv = Path(args.mask_csv) if args.mask_csv else Path(cfg["paths"]["data_root"]) / cfg["dataset"]["chexmask_csv"]
        index = pd.read_csv(work_dir / "tables" / "nih_eval_index.csv").merge(
            pd.read_csv(work_dir / "tables" / "nih_dice.csv"), on="image_id", how="left")
        need = index[(index["role"] == "test") & (index["dice_mean"] >= args.min_dice)]
        print(f"Building the region cache for {len(need)} test images ...", flush=True)
        t0, wanted, parts = time.time(), dict(zip(need["image_id"], need.index)), []
        cols = ["Image Index", "Left Lung", "Right Lung", "Heart", "Height", "Width"]
        for chunk in pd.read_csv(mask_csv, usecols=cols, chunksize=20000):
            parts.append(chunk[chunk["Image Index"].isin(wanted)])
        e = pd.concat(parts).rename(columns={"Left Lung": "rle_left", "Right Lung": "rle_right", "Heart": "rle_heart",
                                             "Height": "h", "Width": "w"})
        e["position"] = e["Image Index"].map(wanted)
        build_region_cache(e[["position", "rle_left", "rle_right", "rle_heart", "h", "w"]], len(index), region_file)
        print(f"Region cache built in {(time.time() - t0) / 60:.1f} min", flush=True)
    regions = open_cache(region_file)

    t = ctr_table(rows, regions)
    t.to_csv(out_dir / "cardiothoracic_ratio.csv", index=False)
    W = patient_weights(rows["patient_id"].to_numpy(), args.boot, cfg["seed"])
    scores = {}
    for m in args.weights:
        f = mdir / f"main_{m}.npz"
        if f.exists():
            store = ScoreStore()
            with np.load(f) as z:
                store.add_phase(z["pos"].copy(), z["scores"], pd.read_csv(mdir / "passes_main.csv", keep_default_na=False))
            scores[m] = store.get(BASELINE_KEY, rows["pos"].to_numpy())[:, TARGET_COLS.index("cardiomegaly")]
    base, plaus = baseline_table(t, W, scores), plausibility(t)
    base.to_csv(out_dir / "ctr_baseline.csv", index=False)
    plaus.to_csv(out_dir / "ctr_plausibility.csv", index=False)

    print("\nCardiomegaly AUROC: cardiothoracic ratio versus the frozen models (95% patient-level CI)")
    for r in base.itertuples():
        d = "" if np.isnan(r.diff_vs_ctr_est) else f"   model - CTR {r.diff_vs_ctr_est:+.3f} ({r.diff_vs_ctr_lo:+.3f}, {r.diff_vs_ctr_hi:+.3f})"
        print(f"  {r.view_subset:<4} {r.score:<32} {r.auroc_est:.3f} ({r.auroc_lo:.3f}, {r.auroc_hi:.3f}){d}")
    print("\nMask plausibility (CTR in positives vs negatives):")
    print(plaus[plaus.view_subset == "PA"].round(3).to_string(index=False))
    print("\nSaved:", out_dir / "cardiothoracic_ratio.csv", "|", out_dir / "ctr_baseline.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
