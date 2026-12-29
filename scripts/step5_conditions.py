"""Step 5: build the region cache, then check every masking condition on real images.

Usage:
    python scripts/step5_conditions.py --n 300
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from shortcut_cxr.cache import open_cache  # noqa: E402
from shortcut_cxr.conditions import (  # noqa: E402
    ALL_CONDITIONS, FINDING_CONDITIONS, FINDINGS, ConditionMasks, build_region_cache, ok_path, unpack_regions)
from shortcut_cxr.config import load_config  # noqa: E402
from shortcut_cxr.env import set_seed  # noqa: E402
from shortcut_cxr.regions import TARGET_REGION  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--min-dice", type=float, default=0.7)
    ap.add_argument("--margin", type=float, default=0.03)
    ap.add_argument("--thoracic", type=float, default=0.02)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--mask-csv", default=None)
    args = ap.parse_args()

    cfg = load_config(ROOT, dataset="nih_cxr14")
    work_dir = Path(args.work_dir) if args.work_dir else Path(cfg["paths"]["work_dir"])
    cache_dir = Path(args.cache_dir) if args.cache_dir else (
        Path("/kaggle/temp") if Path("/kaggle/temp").exists() and (Path("/kaggle/temp") / "nih_224_f16.npy").exists()
        else work_dir / "cache")
    mask_csv = Path(args.mask_csv) if args.mask_csv else Path(cfg["paths"]["data_root"]) / cfg["dataset"]["chexmask_csv"]
    set_seed(cfg["seed"], cfg["deterministic"])

    index = pd.read_csv(work_dir / "tables" / "nih_eval_index.csv").merge(
        pd.read_csv(work_dir / "tables" / "nih_dice.csv"), on="image_id", how="left")
    need = index[(index["role"] == "test") & (index["dice_mean"] >= args.min_dice)]
    images = open_cache(cache_dir / "nih_224_f16.npy")
    region_file = cache_dir / "regions_224_packed.npy"

    if args.rebuild or not region_file.exists() or not ok_path(region_file).exists():
        print(f"Building the region cache for {len(need)} test images (reads the CheXmask file once) ...", flush=True)
        t0 = time.time()
        wanted = dict(zip(need["image_id"], need.index))
        parts = []
        cols = ["Image Index", "Left Lung", "Right Lung", "Heart", "Height", "Width"]
        for chunk in pd.read_csv(mask_csv, usecols=cols, chunksize=20000):
            parts.append(chunk[chunk["Image Index"].isin(wanted)])
        entries = pd.concat(parts).rename(columns={"Left Lung": "rle_left", "Right Lung": "rle_right",
                                                   "Heart": "rle_heart", "Height": "h", "Width": "w"})
        entries["position"] = entries["Image Index"].map(wanted)
        build_region_cache(entries[["position", "rle_left", "rle_right", "rle_heart", "h", "w"]],
                           len(index), region_file, args.margin, args.thoracic)
        print(f"Region cache built in {(time.time() - t0) / 60:.1f} min ({region_file.stat().st_size / 1e9:.2f} GB)")
    regions = open_cache(region_file)
    ok = np.load(ok_path(region_file))
    print(f"Region cache: {int(ok.sum())} images with regions (expected {len(need)})")

    cond = ConditionMasks(regions, images, seed=cfg["seed"])
    rows = need.sample(n=min(args.n, len(need)), random_state=cfg["seed"]).index.to_numpy()

    print(f"\n=== Step 5: masking conditions on {len(rows)} random images ===")
    print("Share of the image HIDDEN by each condition (mean):")
    table, overlap, area_ok = {}, [], []
    for finding in FINDINGS:
        row = {}
        for c in ALL_CONDITIONS:
            fracs = []
            for r in rows:
                m = cond.batch(c, finding, int(r), int(r) + 1)[0]
                fracs.append(m.mean())
                if c == "random_area_matched":
                    target = unpack_regions(np.asarray(regions[r]))[TARGET_REGION[finding]]
                    overlap.append((m & target).sum() / max(target.sum(), 1))
                    area_ok.append(abs(m.sum() - target.sum()) <= 0.05 * target.sum())
            row[c] = np.mean(fracs)
        table[finding] = row
    print(pd.DataFrame(table).T.round(3).to_string())
    touched = []
    for r in rows:
        thoracic = unpack_regions(np.asarray(regions[r]))["thoracic"]
        touched.append(((cond.border | cond.corners) & thoracic).sum() / thoracic.sum())
    print(f"\nThe raw 10% frame plus 20% corners would overlap {np.mean(touched):.1%} of the thoracic region; "
          "the conditions above hide only the non-thoracic part of them.")
    print(f"Random control: mean overlap with the target region {np.mean(overlap):.3f} of its area | "
          f"area within 5% of the target in {np.mean(area_ok):.1%} of cases")

    # Figure: every condition for one effusion-positive image
    pick = need[need["pleural_effusion"] == 1].index[0]
    finding = "pleural_effusion"
    fig, axes = plt.subplots(3, 3, figsize=(11, 11))
    panels = [("baseline", None)] + [(c, c) for c in ALL_CONDITIONS]
    for ax, (title, c) in zip(axes.ravel(), panels):
        img = np.asarray(images[pick], dtype=np.float32).copy()
        if c is not None:
            img[cond.batch(c, finding, int(pick), int(pick) + 1)[0]] = -1024.0
        ax.imshow(img, cmap="gray", vmin=-1024, vmax=1024)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig_dir = work_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.suptitle(f"Conditions for {finding}: {index.loc[pick, 'image_id']}")
    fig.savefig(fig_dir / "conditions_overlay.png", dpi=90, bbox_inches="tight")
    print("\nFigure saved:", fig_dir / "conditions_overlay.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
