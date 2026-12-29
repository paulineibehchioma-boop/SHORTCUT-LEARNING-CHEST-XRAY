"""Step 1: build and verify the NIH master label table.

Usage:
    python scripts/step1_build_nih_table.py                 # uses configs/ (Kaggle or local)
    python scripts/step1_build_nih_table.py --data-dir PATH # point at the data directly
"""
import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
from shortcut_cxr.config import load_config  # noqa: E402
from shortcut_cxr.env import set_seed  # noqa: E402
from shortcut_cxr.labels_nih import (  # noqa: E402
    FINDINGS, TARGETS, add_splits, attach_image_paths, derive_targets,
    filter_adults, read_nih_labels, validate_table)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--check-images", type=int, default=20,
                    help="how many random images to open as a readability check")
    args = ap.parse_args()

    cfg = load_config(ROOT, dataset="nih_cxr14")
    data_dir = Path(args.data_dir) if args.data_dir else Path(cfg["paths"]["data_root"]) / cfg["dataset"]["input_subdir"]
    work_dir = Path(args.work_dir) if args.work_dir else Path(cfg["paths"]["work_dir"])
    set_seed(cfg["seed"], cfg["deterministic"])

    df = read_nih_labels(data_dir)
    n_all = len(df)
    df = add_splits(df, data_dir)
    df = derive_targets(df)
    n_children = int((df["age"] < 18).sum())
    n_too_old = int((df["age"] > 100).sum())
    df = filter_adults(df, 18, 100)
    df = attach_image_paths(df, data_dir)

    print("=== Step 1: NIH master label table ===")
    print(f"Data directory : {data_dir}")
    print(f"Rows read      : {n_all}")
    print(f"Dropped        : {n_children} under 18, {n_too_old} over 100")
    print(f"Rows kept      : {len(df)}   | patients: {df['patient_id'].nunique()}")

    print("\nPer split (images, patients, positives):")
    rows = []
    for split, g in df.groupby("split"):
        row = {"split": split, "images": len(g), "patients": g["patient_id"].nunique()}
        row.update({t: int(g[t].sum()) for t in TARGETS})
        row["nih_strict_normal"] = int(g["nih_strict_normal"].sum())
        rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False))

    print("\nCardiomegaly positives by view (PA is the primary analysis):")
    print(df.loc[df.cardiomegaly == 1, "view"].value_counts().to_string())
    print("\nView position, all kept images:")
    print(df["view"].value_counts().to_string())
    print("\nOur 'no_finding' images that still carry another NIH finding:",
          int(((df.no_finding == 1) & (df.nih_strict_normal == 0)).sum()))

    problems = validate_table(df)
    print("\nValidation:", "ALL CHECKS PASSED" if not problems else "PROBLEMS FOUND")
    for p in problems:
        print("  -", p)

    # Readability check: open a few random images.
    from PIL import Image
    rng = random.Random(cfg["seed"])
    sample = rng.sample(list(df["image_path"].dropna()), min(args.check_images, len(df)))
    bad = 0
    sizes = set()
    for path in sample:
        try:
            with Image.open(path) as im:
                sizes.add((im.size, im.mode))
        except Exception as err:  # noqa: BLE001
            bad += 1
            print("  unreadable:", path, err)
    print(f"\nImage readability: opened {len(sample) - bad}/{len(sample)} random images")
    print("Image sizes and modes seen:", sorted(sizes))

    out_dir = work_dir / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    keep = ["image_id", "patient_id", "split", "view", "age", "sex", "nih_labels"] + TARGETS + ["nih_strict_normal", "image_path"]
    df[keep].to_csv(out_dir / "nih_master.csv", index=False)
    (out_dir / "nih_master_summary.json").write_text(json.dumps({
        "rows_read": n_all, "dropped_under_18": n_children, "dropped_over_100": n_too_old,
        "rows_kept": len(df), "problems": problems}, indent=2))
    print(f"\nSaved: {out_dir / 'nih_master.csv'}")
    return 0 if not problems and bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
