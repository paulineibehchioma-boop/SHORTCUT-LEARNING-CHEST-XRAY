"""Build the label file and a working sample from the Kaggle VinBigData version of VinDr-CXR.

The competition's train.csv has one row per drawn box: image_id, class_name, class_id, rad_id, x_min ... y_max.
"No finding" rows have empty boxes. Every training image was read by three radiologists. This script
  1. turns the boxes into image-level labels per radiologist,
  2. applies the majority rule (a finding is present when MORE THAN HALF of the radiologists who read the image marked it,
     i.e. at least 2 of 3),
  3. maps the findings onto the project's three targets:
        pneumonia_consolidation = Consolidation      (this version has no separate 'Pneumonia' class)
        cardiomegaly            = Cardiomegaly
        pleural_effusion        = Pleural effusion
  4. picks a sample (all images cannot be run in a reasonable time): up to --n-pos positives per finding plus --n-neg
     images that have none of the three findings, and links those images into --out-dir so step10a can read the folder.

Usage:
    python scripts/make_vindr_labels_from_kaggle.py --comp-dir /kaggle/input/competitions/vinbigdata-chest-xray-abnormalities-detection \
        --out-dir /kaggle/working/vindr_sample --labels /kaggle/working/vindr_labels.csv
The sample is NOT a random sample of VinDr (positives are over-represented on purpose), so prevalence, ECE and Brier
score are meaningless; sensitivity, specificity and AUROC are not affected by how many negatives are drawn.
"""
import argparse
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from shortcut_cxr.findings import FINDINGS, SPEC  # noqa: E402

TARGET_CLASSES = {f: SPEC[f]["vindr"] for f in FINDINGS}      # finding -> VinDr class names (findings.py)
ALL_CLASSES = sorted({c for v in TARGET_CLASSES.values() for c in v})


def image_level(train: pd.DataFrame) -> pd.DataFrame:
    """One row per image: strict-majority label per finding (+ strict_normal and n_annotators)."""
    need = {"image_id", "class_name", "rad_id"}
    if not need <= set(train.columns):
        raise KeyError(f"train.csv lacks {sorted(need - set(train.columns))}; it has {list(train.columns)}")
    d = train[["image_id", "class_name", "rad_id"]].copy()
    d["class_name"] = d["class_name"].astype(str).str.strip()
    per_rad = d.assign(v=1).pivot_table(index=["image_id", "rad_id"], columns="class_name", values="v",
                                        aggfunc="max", fill_value=0).reset_index()
    for c in ALL_CLASSES + ["No finding"]:
        if c not in per_rad:
            per_rad[c] = 0
    g = per_rad.groupby("image_id", sort=False)
    out = pd.DataFrame({"n_annotators": g["rad_id"].nunique()})
    for f, classes in TARGET_CLASSES.items():          # present when ANY of its classes reaches the majority
        out[f] = sum((g[c].mean() > 0.5).astype(int) for c in classes).clip(upper=1)
    out["strict_normal"] = (g["No finding"].mean() > 0.5).astype(int)
    return out.reset_index()


def choose_sample(lab: pd.DataFrame, n_pos: int, n_neg: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    pick = set()
    for f in TARGET_CLASSES:
        ids = lab.loc[lab[f] == 1, "image_id"].to_numpy()
        take = ids if len(ids) <= n_pos else rng.choice(ids, n_pos, replace=False)
        pick.update(take.tolist())
    none = lab.loc[lab[list(TARGET_CLASSES)].sum(axis=1) == 0]
    ids = none["image_id"].to_numpy()
    take = ids if len(ids) <= n_neg else rng.choice(ids, n_neg, replace=False)
    pick.update(take.tolist())
    return lab[lab["image_id"].isin(pick)].reset_index(drop=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--comp-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--n-pos", type=int, default=400, help="at most this many positive images per finding")
    ap.add_argument("--n-neg", type=int, default=1200, help="images with none of the three findings")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-annotators", type=int, default=3,
                    help="images read by fewer radiologists are left out (the majority rule needs 3)")
    args = ap.parse_args(argv)
    comp = Path(args.comp_dir)
    train_csv = comp / "train.csv"
    if not train_csv.exists():
        raise SystemExit(f"{train_csv} not found; check --comp-dir")
    lab = image_level(pd.read_csv(train_csv))
    print(f"Images in train.csv: {len(lab)}  (annotators per image: {lab['n_annotators'].value_counts().to_dict()})")
    lab = lab[lab["n_annotators"] >= args.min_annotators].reset_index(drop=True)
    files = {p.stem: p for p in (comp / "train").rglob("*") if p.is_file() and p.suffix.lower() in (".dicom", ".dcm")}
    lab = lab[lab["image_id"].isin(files)].reset_index(drop=True)
    print(f"Usable images (3 radiologists, file present): {len(lab)}")
    print("Positives by the majority rule (whole train set):")
    for f in TARGET_CLASSES:
        print(f"   {f:25s} {int(lab[f].sum()):6d}")
    print(f"   none of the findings    {int((lab[list(TARGET_CLASSES)].sum(axis=1) == 0).sum()):6d}"
          f"   (of which VinDr 'No finding': {int(((lab[list(TARGET_CLASSES)].sum(axis=1) == 0) & (lab['strict_normal'] == 1)).sum())})")
    sample = choose_sample(lab, args.n_pos, args.n_neg, args.seed)
    out = Path(args.out_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for i in sample["image_id"]:
        dst = out / f"{i}{files[i].suffix.lower()}"
        try:
            os.symlink(files[i], dst)
        except OSError:
            shutil.copy2(files[i], dst)
    sample = sample.assign(file=[f"{i}{files[i].suffix.lower()}" for i in sample["image_id"]])
    sample[["file"] + list(TARGET_CLASSES) + ["strict_normal"]].to_csv(args.labels, index=False)
    print(f"Sample: {len(sample)} images linked into {out}")
    for f in TARGET_CLASSES:
        n = int(sample[f].sum())
        print(f"   {f:25s} positives {n:5d}   negatives {len(sample) - n:5d}")
    print("NOTE: the sample is enriched with positives on purpose: prevalence, ECE and Brier score are not meaningful.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
