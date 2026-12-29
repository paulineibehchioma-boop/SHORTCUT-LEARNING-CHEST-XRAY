"""Step 2: run one frozen model on a sample of the NIH table and sanity-check the scores.

Usage:
    python scripts/step2_predict.py --weights chex --split test --limit 500
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from shortcut_cxr.config import load_config  # noqa: E402
from shortcut_cxr.env import set_seed  # noqa: E402
from shortcut_cxr.models_xrv import (  # noqa: E402
    SCORE_COLUMNS, make_torch_predict_fn, predict_table)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", default="chex", help="chex, pc, mimic_ch, ...")
    ap.add_argument("--split", default="test", choices=["test", "train_val"])
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--table", default=None, help="path to nih_master.csv")
    ap.add_argument("--work-dir", default=None)
    args = ap.parse_args()

    cfg = load_config(ROOT, dataset="nih_cxr14")
    work_dir = Path(args.work_dir) if args.work_dir else Path(cfg["paths"]["work_dir"])
    table_path = Path(args.table) if args.table else work_dir / "tables" / "nih_master.csv"
    set_seed(cfg["seed"], cfg["deterministic"])

    tbl = pd.read_csv(table_path)
    tbl = tbl[tbl["split"] == args.split]
    sample = tbl.sample(n=min(args.limit, len(tbl)), random_state=cfg["seed"]).reset_index(drop=True)

    device = "cuda"
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        device = "cpu"

    predict_fn, pathologies = make_torch_predict_fn(args.weights, device)
    preds, seconds = predict_table(sample, predict_fn, pathologies, batch_size=args.batch_size)

    print(f"=== Step 2: model '{args.weights}' on {len(sample)} NIH '{args.split}' images ({device}) ===")
    print(f"Time: {seconds:.1f} s  ({len(sample) / seconds:.1f} images/s)")
    full = (tbl["split"] == args.split).sum()
    print(f"Estimated time for all {full} '{args.split}' images: {full / (len(sample) / seconds) / 60:.1f} min")

    print("\nScore summary (all should lie between 0 and 1):")
    print(preds[SCORE_COLUMNS].describe().loc[["min", "mean", "max"]].round(3).to_string())
    problems = []
    if preds[SCORE_COLUMNS].isna().any().any():
        problems.append("NaN scores found")
    if ((preds[SCORE_COLUMNS] < 0) | (preds[SCORE_COLUMNS] > 1)).any().any():
        problems.append("scores outside 0..1")
    if len(preds) != len(sample):
        problems.append("row count mismatch")

    merged = sample.merge(preds, on="image_id", suffixes=("_label", "_score"))
    print("\nPlausibility check: mean score for positive vs negative images")
    print("(a working model should score positives higher; this is not yet the formal evaluation)")
    for t in SCORE_COLUMNS:
        pos = merged.loc[merged[f"{t}_label"] == 1, f"{t}_score"]
        neg = merged.loc[merged[f"{t}_label"] == 0, f"{t}_score"]
        print(f"  {t:<24} positives n={len(pos):<4} mean={pos.mean():.3f} | negatives n={len(neg):<4} mean={neg.mean():.3f}")

    out_dir = work_dir / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"nih_cxr14_{args.weights}_{args.split}_n{len(sample)}_baseline.csv"
    preds.to_csv(out, index=False)
    print("\nChecks:", "ALL PASSED" if not problems else problems)
    print("Saved:", out)
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
