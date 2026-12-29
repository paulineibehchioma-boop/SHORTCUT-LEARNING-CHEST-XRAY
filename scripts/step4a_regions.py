"""Step 4a/4b: build the anatomical regions on the model grid (224 x 224) and check them.

Usage:
    python scripts/step4a_regions.py --n 300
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
from PIL import Image  # noqa: E402
from shortcut_cxr.config import load_config  # noqa: E402
from shortcut_cxr.env import set_seed  # noqa: E402
from shortcut_cxr.regions import (  # noqa: E402
    REGION_NAMES, build_regions, check_nesting, decode_rle, grow, region_fractions, to_model_grid)

GRID = 224


def masks_on_grid(row):
    """Decode a row's three CheXmask masks and move them to the 224 x 224 model grid."""
    h, w = int(row.h), int(row.w)
    return [to_model_grid(decode_rle(r, h, w), GRID) for r in (row.rle_left, row.rle_right, row.rle_heart)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--min-dice", type=float, default=0.7)
    ap.add_argument("--margin", type=float, default=0.03, help="pleural margin, share of image width")
    ap.add_argument("--thoracic", type=float, default=0.02, help="thoracic growth, share of image width")
    ap.add_argument("--mask-csv", default=None)
    ap.add_argument("--table", default=None)
    ap.add_argument("--work-dir", default=None)
    args = ap.parse_args()

    cfg = load_config(ROOT, dataset="nih_cxr14")
    work_dir = Path(args.work_dir) if args.work_dir else Path(cfg["paths"]["work_dir"])
    table_path = Path(args.table) if args.table else work_dir / "tables" / "nih_master.csv"
    mask_csv = Path(args.mask_csv) if args.mask_csv else Path(cfg["paths"]["data_root"]) / cfg["dataset"]["chexmask_csv"]
    set_seed(cfg["seed"], cfg["deterministic"])

    tbl = pd.read_csv(table_path)
    cols = ["Image Index", "Dice RCA (Mean)", "Left Lung", "Right Lung", "Heart", "Height", "Width"]
    cm = pd.read_csv(mask_csv, usecols=cols).rename(columns={
        "Image Index": "image_id", "Dice RCA (Mean)": "dice_mean", "Left Lung": "rle_left",
        "Right Lung": "rle_right", "Heart": "rle_heart", "Height": "h", "Width": "w"})
    m = tbl.merge(cm, on="image_id", how="inner")
    m = m[m["dice_mean"] >= args.min_dice]
    sample = m.sample(n=min(args.n, len(m)), random_state=cfg["seed"]).reset_index(drop=True)

    print(f"=== Step 4b: regions on the {GRID} x {GRID} model grid, {len(sample)} random images (Dice >= {args.min_dice}) ===")
    print(f"Pleural band: {args.margin:.0%} of width | thoracic growth: {args.thoracic:.0%} of width")

    t_decode = t_regions = 0.0
    fractions, problems, heart_new, heart_old = [], [], [], []
    for row in sample.itertuples():
        t0 = time.time()
        left, right, heart = masks_on_grid(row)
        t1 = time.time()
        regions = build_regions(left, right, heart, args.margin, args.thoracic)
        t_decode += t1 - t0
        t_regions += time.time() - t1
        fractions.append(region_fractions(regions))
        problems += [f"{row.image_id}: {p}" for p in check_nesting(regions)]
        if heart.any():
            heart_new.append((regions["pleural"] & heart).sum() / heart.sum())
            plain = grow(left | right, int(round(args.margin * GRID)))
            heart_old.append((plain & heart).sum() / heart.sum())

    n = len(sample)
    print(f"\nTime per image: decode + resize {t_decode / n * 1000:.0f} ms | build regions {t_regions / n * 1000:.0f} ms")
    print(f"Estimated time for all 106,863 images, one core: {(t_decode + t_regions) / n * 106863 / 60:.0f} min")

    fr = pd.DataFrame(fractions)[REGION_NAMES]
    print("\nShare of the image covered by each region:")
    print(fr.describe().loc[["mean", "min", "max"]].round(3).to_string())
    print("\nNesting checks (lung in pleural in thoracic; heart in thoracic; complement):",
          "ALL PASSED" if not problems else f"{len(problems)} PROBLEMS")
    for p in problems[:5]:
        print("  -", p)

    print("\nOverlap between the effusion target region and the heart (the effusion cross-region):")
    print(f"  share of the heart inside the pleural region : mean {np.mean(heart_new):.3f}  (this fix)")
    print(f"  share of the heart inside a plain lung+margin: mean {np.mean(heart_old):.3f}  (before the fix)")

    # Overlay: one example each of effusion, cardiomegaly, pneumonia/consolidation, strict normal
    picks = []
    for label, query in [("effusion", "pleural_effusion == 1"), ("cardiomegaly", "cardiomegaly == 1"),
                         ("pneumonia/consolidation", "pneumonia_consolidation == 1"),
                         ("normal", "nih_strict_normal == 1")]:
        found = sample.query(query)
        if len(found):
            picks.append((label, found.iloc[0]))
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    styles = {"lung": "deepskyblue", "pleural": "cyan", "cardiac": "red", "thoracic": "yellow"}
    for ax, (label, row) in zip(axes.ravel(), picks):
        left, right, heart = masks_on_grid(row)
        regions = build_regions(left, right, heart, args.margin, args.thoracic)
        img = Image.open(row.image_path).convert("L")
        side = min(img.size)
        x0, y0 = (img.size[0] - side) // 2, (img.size[1] - side) // 2
        view = img.crop((x0, y0, x0 + side, y0 + side)).resize((GRID, GRID), Image.BILINEAR)
        ax.imshow(np.array(view), cmap="gray")
        for name, color in styles.items():
            ax.contour(regions[name].astype(float), levels=[0.5], colors=color, linewidths=1.2)
        ax.set_title(f"{label}: {row.image_id} ({row['view']})", fontsize=9)
        ax.axis("off")
    fig_dir = work_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_path = fig_dir / "regions_overlay.png"
    fig.savefig(fig_path, dpi=100, bbox_inches="tight")
    print(f"\nOverlay saved: {fig_path}")
    print("Colours: blue = lung, cyan = lung + pleural band, red = heart, yellow = thoracic region")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
