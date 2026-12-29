"""Step 1b: VinDr-CXR master table (labels in the project's target definitions) and optional 8-bit PNG conversion.

Usage (on Kaggle, after attaching the VinDr-CXR data):
    python scripts/inspect_vindr.py --dir /kaggle/input/<vindr folder>            # look first!
    python scripts/step1b_build_vindr_table.py --dir /kaggle/input/<vindr folder> --limit 200 --convert-png
    python scripts/step1b_build_vindr_table.py --dir /kaggle/input/<vindr folder> --convert-png

Writes <work>/tables/vindr_master.csv in the same layout as nih_master.csv (every image is split='test', view='PA').
With --convert-png each image is written as a 1024 x 1024 8-bit PNG (see src/shortcut_cxr/dicom_io.py for the exact
scaling) so that the rest of the pipeline reads it like an NIH image; image_path then points at the PNG.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from shortcut_cxr.labels_vindr import (  # noqa: E402
    FINDINGS, aggregate_radiologists, clean_columns, derive_targets, validate)

IMAGE_EXT = (".dicom", ".dcm", ".png", ".jpg", ".jpeg")


def find_label_files(root: Path) -> list:
    files = sorted(p for p in root.rglob("*.csv") if "image_label" in p.name.lower())
    return files


def find_images(root: Path) -> dict:
    out = {}
    for p in root.rglob("*"):
        if p.suffix.lower() in IMAGE_EXT and p.is_file():
            out.setdefault(p.stem, p)
    return out


def build_table(root: Path, limit=None, png_dir=None, reader=None, size: int = 1024):
    """Return (table, report). `reader(path) -> uint8 array` is injectable so tests need no DICOM library."""
    label_files = find_label_files(root)
    if not label_files:
        raise FileNotFoundError(f"no 'image_labels*.csv' found under {root}; run scripts/inspect_vindr.py")
    parts = []
    for f in label_files:
        d = clean_columns(pd.read_csv(f))
        agg = aggregate_radiologists(d)
        agg["label_file"] = f.name
        parts.append(agg)
    df = pd.concat(parts, ignore_index=True)
    df = derive_targets(df)
    images = find_images(root)
    df["image_path"] = df["image_id"].map(lambda i: str(images[i]) if i in images else np.nan)
    report = dict(label_files=[f.name for f in label_files], n_labelled=len(df), n_with_image=int(df["image_path"].notna().sum()))
    df = df[df["image_path"].notna()].reset_index(drop=True)
    if limit:
        df = df.head(limit)
    df["patient_id"] = df["image_id"]                  # the public release carries no patient identifier
    df["split"] = "test"
    df["view"] = "PA"
    df["age"] = np.nan
    df["sex"] = ""
    df["nih_labels"] = ""
    if png_dir is not None:
        from PIL import Image
        reader = reader or __import__("shortcut_cxr.dicom_io", fromlist=["read_dicom_uint8"]).read_dicom_uint8
        png_dir = Path(png_dir)
        png_dir.mkdir(parents=True, exist_ok=True)
        new_paths, failed = [], 0
        for i, p in enumerate(df["image_path"]):
            out = png_dir / f"{df['image_id'].iloc[i]}.png"
            try:
                if not out.exists():
                    if Path(p).suffix.lower() in (".dicom", ".dcm"):
                        arr = reader(p)
                    else:                              # an already-converted PNG/JPEG: squash to the same grid
                        from shortcut_cxr.dicom_io import squash_square
                        arr = squash_square(np.asarray(Image.open(p).convert("L")), size)
                    Image.fromarray(arr).save(out)
                new_paths.append(str(out))
            except Exception as e:                     # keep going, count the failures
                failed += 1
                new_paths.append(np.nan)
                if failed <= 3:
                    print(f"  could not convert {p}: {e}")
            if (i + 1) % 2000 == 0:
                print(f"  converted {i + 1} / {len(df)}", flush=True)
        df["image_path"] = new_paths
        report["n_conversion_failed"] = failed
        df = df[df["image_path"].notna()].reset_index(drop=True)
    report["problems"] = validate(df)
    keep = ["image_id", "patient_id", "split", "view", "age", "sex", "nih_labels"] + \
           FINDINGS + ["no_finding", "strict_normal", "nih_strict_normal", "n_annotators", "image_path"]
    return df[keep], report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True, help="folder that contains the VinDr-CXR images and annotations")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--convert-png", action="store_true", help="write 8-bit 1024x1024 PNGs under <work>/vindr_png")
    ap.add_argument("--work-dir", default="/kaggle/working")
    args = ap.parse_args(argv)
    work = Path(args.work_dir)
    (work / "tables").mkdir(parents=True, exist_ok=True)
    print("=== Step 1b: VinDr-CXR master table ===")
    table, rep = build_table(Path(args.dir), args.limit, work / "vindr_png" if args.convert_png else None)
    print(f"Label files   : {rep['label_files']}")
    print(f"Labelled      : {rep['n_labelled']} images, {rep['n_with_image']} have an image file"
          + (f", {rep.get('n_conversion_failed', 0)} failed to convert" if args.convert_png else ""))
    print(f"Rows kept     : {len(table)}")
    for f in FINDINGS + ["no_finding", "strict_normal"]:
        print(f"  {f:<24} positives {int(table[f].sum()):6d}  ({100 * table[f].mean():5.2f}%)")
    print("Validation    :", "ALL CHECKS PASSED" if not rep["problems"] else rep["problems"])
    table.to_csv(work / "tables" / "vindr_master.csv", index=False)
    print("\nSaved:", work / "tables" / "vindr_master.csv")
    return 0 if not rep["problems"] else 1


if __name__ == "__main__":
    sys.exit(main())
