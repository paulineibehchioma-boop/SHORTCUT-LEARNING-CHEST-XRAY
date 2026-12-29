"""Step 6a: run the masking experiments and save per-image probabilities.

Usage (quick trial first, then the full run):
    python scripts/step6_run_masking.py --limit 300
    python scripts/step6_run_masking.py

Interrupted runs continue where they stopped (finished shards are kept).
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from shortcut_cxr.cache import open_cache, sample_validation_patients  # noqa: E402
from shortcut_cxr.conditions import ConditionMasks, ok_path  # noqa: E402
from shortcut_cxr.config import load_config  # noqa: E402
from shortcut_cxr.env import set_seed  # noqa: E402
from shortcut_cxr.experiments import (  # noqa: E402
    alt_passes, assemble_phase, baseline_check, control_passes, main_passes, run_phase)
from shortcut_cxr.experiments import TimeBudgetReached  # noqa: E402
from shortcut_cxr.findings import FINDINGS  # noqa: E402
from shortcut_cxr.fills import DEFAULT_SIGMA  # noqa: E402

from shortcut_cxr.findings import TARGETS as LABELS  # noqa: E402


def load_models(weights, device):
    from shortcut_cxr.models_xrv import make_torch_predict_fn
    return {w: make_torch_predict_fn(w, device) for w in weights}


def main(argv=None, load_models_fn=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", nargs="+", default=["chex", "pc", "mimic_ch"])
    ap.add_argument("--placements", type=int, default=5, help="random-control placements per image (black fill)")
    ap.add_argument("--alt-fills", nargs="*", default=["mean_grey", "blur"])
    ap.add_argument("--alt-placements", type=int, default=5)
    ap.add_argument("--alt-images", type=int, default=8000, help="size of the patient-level subset for the extra fills")
    ap.add_argument("--control-placements", type=int, default=3,
                    help="area-matched random controls per image for each non-anatomical condition (0 = skip)")
    ap.add_argument("--sigma", type=float, default=DEFAULT_SIGMA, help="blur sigma on the 224 grid")
    ap.add_argument("--min-dice", type=float, default=0.7)
    ap.add_argument("--shard-size", type=int, default=512)
    ap.add_argument("--max-hours", type=float, default=None,
                    help="stop cleanly (exit code 75) after the shard that passes this running time; run the step "
                         "again later and it continues with the unfinished shards")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4, help="threads for the random-ellipse control")
    ap.add_argument("--phase", choices=["all", "main", "fills", "controls"], default="all")
    ap.add_argument("--limit", type=int, default=None, help="quick trial: only the first N eligible test images")
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--cache-dir", default=None)
    args = ap.parse_args(argv)

    cfg = load_config(ROOT, dataset="nih_cxr14")
    work_dir = Path(args.work_dir) if args.work_dir else Path(cfg["paths"]["work_dir"])
    cache_dir = Path(args.cache_dir) if args.cache_dir else (
        Path("/kaggle/temp") if Path("/kaggle/temp").exists() and (Path("/kaggle/temp") / "nih_224_f16.npy").exists()
        else work_dir / "cache")
    out_dir = work_dir / ("masking_trial" if args.limit else "masking")
    shard_dir = out_dir / "shards"
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(cfg["seed"], cfg["deterministic"])

    index = pd.read_csv(work_dir / "tables" / "nih_eval_index.csv").merge(
        pd.read_csv(work_dir / "tables" / "nih_dice.csv"), on="image_id", how="left")
    images = open_cache(cache_dir / "nih_224_f16.npy")
    region_file = cache_dir / "regions_224_packed.npy"
    ok = np.load(ok_path(region_file))
    regions = open_cache(region_file)
    eligible = index[(index["role"] == "test") & (index["dice_mean"] >= args.min_dice) & ok]
    if args.limit:
        eligible = eligible.head(args.limit)
    rows = eligible.index.to_numpy()
    sub = sample_validation_patients(eligible, min(args.alt_images, len(eligible)), cfg["seed"])
    in_subset = eligible.index.isin(sub.index)
    sub_rows = eligible.index[in_subset].to_numpy()
    print(f"=== Step 6a: {len(rows)} test images (Dice >= {args.min_dice}), "
          f"{len(sub_rows)} in the extra-fill subset, models {args.weights} ===")

    table = eligible[["image_id", "patient_id", "view"] + LABELS].copy()
    table.insert(0, "pos", rows)
    table["in_fill_subset"] = in_subset
    table.to_csv(out_dir / "rows.csv", index=False)

    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        device = "cpu"
    models = (load_models_fn or load_models)(args.weights, device)
    masker = ConditionMasks(regions, images, seed=cfg["seed"])
    masker.workers = args.workers

    versions = {}
    for name in ("numpy", "scipy", "pandas", "torch", "torchxrayvision"):
        try:
            versions[name] = __import__(name).__version__
        except Exception:  # noqa: BLE001
            versions[name] = None
    (out_dir / "run_config.json").write_text(json.dumps(
        dict(args=vars(args), seed=cfg["seed"], device=device, versions=versions,
             n_rows=int(len(rows)), n_fill_subset=int(len(sub_rows))), indent=2))

    (out_dir / "findings.json").write_text(json.dumps(list(FINDINGS)))     # lets a later session check the shards fit

    common = dict(masker=masker, images=images, models=models, shard_dir=shard_dir,
                  shard_size=args.shard_size, batch_size=args.batch_size, sigma=args.sigma,
                  stop_at=None if args.max_hours is None else time.time() + 3600 * args.max_hours)
    problems = []
    try:
        return _phases(args, common, rows, sub_rows, shard_dir, out_dir, work_dir, models, problems)
    except TimeBudgetReached as e:
        print(f"\nPAUSED: {e}. Finished shards are saved; run this step again (with this output attached) to continue.")
        return 75


def _phases(args, common, rows, sub_rows, shard_dir, out_dir, work_dir, models, problems):
    if args.phase in ("all", "main"):
        passes = main_passes(args.placements)
        print(f"\nMain phase: {len(passes)} passes (baseline + conditions, black fill)")
        run_phase("main", rows, passes, **common)
        paths = assemble_phase("main", rows, passes, list(models), shard_dir, out_dir)
        for name, p in paths.items():
            baseline_csv = work_dir / "predictions" / f"nih_{name}_baseline.csv"
            if baseline_csv.exists():
                with np.load(p) as z:
                    diff = baseline_check(z["scores"], rows, baseline_csv, passes)
                print(f"  [{name}] baseline pass vs Step 3 predictions: max abs difference {diff:.2e}")
                if diff > 1e-3:
                    problems.append(f"{name}: baseline differs from Step 3 by {diff:.2e}")
            else:
                print(f"  [{name}] no Step 3 baseline file to compare with")
    if args.phase in ("all", "fills") and args.alt_fills:
        passes = alt_passes(args.alt_fills, args.alt_placements)
        print(f"\nFill phase: {len(passes)} passes on {len(sub_rows)} images")
        run_phase("fills", sub_rows, passes, **common)
        assemble_phase("fills", sub_rows, passes, list(models), shard_dir, out_dir)
    if args.phase in ("all", "controls") and args.control_placements > 0:
        passes = control_passes(args.control_placements)
        print(f"\nControl phase: {len(passes)} passes (area-matched random controls for the non-anatomical conditions)")
        run_phase("controls", rows, passes, **common)
        assemble_phase("controls", rows, passes, list(models), shard_dir, out_dir)
    print("\nChecks:", "ALL PASSED" if not problems else problems)
    print("Saved to:", out_dir)
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
