"""Step 3a: cache the 224 x 224 evaluation images, then score them with each frozen model.

Usage:
    python scripts/step3a_predict_cache.py --weights chex pc mimic_ch --val-images 10000
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from shortcut_cxr.cache import (  # noqa: E402
    build_cache, open_cache, predict_from_cache, sample_validation_patients)
from shortcut_cxr.config import load_config  # noqa: E402
from shortcut_cxr.env import set_seed  # noqa: E402
from shortcut_cxr.labels_nih import TARGETS  # noqa: E402
from shortcut_cxr.models_xrv import SCORE_COLUMNS, make_torch_predict_fn  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", nargs="+", default=["chex", "pc", "mimic_ch"])
    ap.add_argument("--val-images", type=int, default=10000)
    ap.add_argument("--table", default=None)
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--limit", type=int, default=None, help="use only the first N rows (quick trial)")
    ap.add_argument("--reuse-cache", action="store_true", help="skip rebuilding the image cache if it already exists")
    args = ap.parse_args()

    cfg = load_config(ROOT, dataset="nih_cxr14")
    work_dir = Path(args.work_dir) if args.work_dir else Path(cfg["paths"]["work_dir"])
    table_path = Path(args.table) if args.table else work_dir / "tables" / "nih_master.csv"
    cache_dir = Path("/kaggle/temp") if Path("/kaggle/temp").exists() else work_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    set_seed(cfg["seed"], cfg["deterministic"])

    tbl = pd.read_csv(table_path)
    test = tbl[tbl["split"] == "test"]
    val = sample_validation_patients(tbl[tbl["split"] == "train_val"], args.val_images, cfg["seed"])
    assert not set(val["patient_id"]) & set(test["patient_id"]), "patient leak between validation and test"
    index = pd.concat([val.assign(role="val"), test.assign(role="test")]).reset_index(drop=True)
    if args.limit:
        index = index.head(args.limit)
    keep = ["image_id", "patient_id", "role", "view", "age"] + TARGETS + ["nih_strict_normal", "image_path"]
    (work_dir / "tables").mkdir(parents=True, exist_ok=True)
    index[keep].to_csv(work_dir / "tables" / "nih_eval_index.csv", index=False)
    print(f"=== Step 3a: {len(index)} images ({(index.role == 'val').sum()} validation, {(index.role == 'test').sum()} test) ===")

    cache_file = cache_dir / "nih_224_f16.npy"
    start = time.time()
    if args.reuse_cache and cache_file.exists() and open_cache(cache_file).shape[0] == len(index):
        print(f"Reusing the existing cache: {cache_file}")
    else:
        build_cache(index["image_path"], cache_file, progress_every=20)
        print(f"Cache built in {(time.time() - start) / 60:.1f} min: {cache_file} ({cache_file.stat().st_size / 1e9:.2f} GB)")
    cache = open_cache(cache_file)

    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        device = "cpu"

    out_dir = work_dir / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    problems = []
    for weights in args.weights:
        predict_fn, pathologies = make_torch_predict_fn(weights, device)
        start = time.time()
        preds = predict_from_cache(cache, predict_fn, pathologies)
        seconds = time.time() - start
        table = pd.concat([index[["image_id", "role"]], preds], axis=1)
        out = out_dir / f"nih_{weights}_baseline.csv"
        table.to_csv(out, index=False)
        bad = bool(preds[SCORE_COLUMNS].isna().any().any()) or bool(((preds[SCORE_COLUMNS] < 0) | (preds[SCORE_COLUMNS] > 1)).any().any())
        if bad:
            problems.append(weights)
        print(f"\n[{weights}] {len(preds)} images scored in {seconds:.0f} s ({len(preds) / seconds:.0f} images/s) -> {out.name}")
        merged = index[["role"] + TARGETS].join(preds[SCORE_COLUMNS], rsuffix="_score")
        test_rows = merged[merged["role"] == "test"]
        for t in SCORE_COLUMNS:
            pos = test_rows.loc[test_rows[t] == 1, f"{t}_score"].mean()
            neg = test_rows.loc[test_rows[t] == 0, f"{t}_score"].mean()
            print(f"  {t:<24} mean score positives {pos:.3f} | negatives {neg:.3f}")
    print("\nChecks:", "ALL PASSED" if not problems else f"bad scores for {problems}")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
