"""Look at a VinDr-CXR download BEFORE building anything: folder layout, label files, one DICOM, mask-id overlap.

Usage:
    python scripts/inspect_vindr.py --dir /kaggle/input/<vindr folder>
    python scripts/inspect_vindr.py --dir <vindr folder> --chexmask-csv <path to the VinDr-CXR CheXmask csv>
Takes about a minute and prints what the later steps depend on; send the output if anything looks unexpected.
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

IMAGE_EXT = (".dicom", ".dcm", ".png", ".jpg", ".jpeg")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--chexmask-csv", default=None)
    args = ap.parse_args(argv)
    root = Path(args.dir)
    print(f"=== VinDr-CXR inspection of {root} ===")
    if not root.exists():
        print("folder does not exist")
        return 1
    print("\nTop-level content:")
    for p in sorted(root.iterdir())[:20]:
        print("  ", p.name + ("/" if p.is_dir() else ""))
    files = [p for p in root.rglob("*") if p.is_file()]
    ext = Counter(p.suffix.lower() for p in files)
    print("\nFile types:", dict(ext.most_common(8)))
    images = [p for p in files if p.suffix.lower() in IMAGE_EXT]
    print(f"Images found: {len(images)}   example: {images[0] if images else 'none'}")

    print("\nCSV files:")
    ids_in_labels = set()
    for p in sorted(root.rglob("*.csv"))[:12]:
        try:
            d = pd.read_csv(p, nrows=2000)
        except Exception as e:
            print(f"  {p.name}: unreadable ({e})")
            continue
        print(f"  {p.relative_to(root)}  columns: {list(d.columns)[:14]}{' ...' if d.shape[1] > 14 else ''}")
        if "image_label" in p.name.lower():
            full = pd.read_csv(p)
            idc = [c for c in full.columns if c.lower().replace("_", "") == "imageid"]
            if idc:
                ids_in_labels |= set(full[idc[0]].astype(str))
                rad = [c for c in full.columns if "rad" in c.lower()]
                print(f"     rows {len(full)}, images {full[idc[0]].nunique()}, "
                      f"radiologist column {rad[0] if rad else 'none'}"
                      + (f" ({full[rad[0]].nunique()} distinct)" if rad else ""))
    if ids_in_labels and images:
        stems = {p.stem for p in images}
        print(f"\nLabelled ids that have an image file: {len(ids_in_labels & stems)} / {len(ids_in_labels)}")

    if images and images[0].suffix.lower() in (".dicom", ".dcm"):
        try:
            import pydicom
            ds = pydicom.dcmread(str(images[0]))
            keys = ["PhotometricInterpretation", "BitsStored", "Rows", "Columns", "PixelSpacing", "WindowCenter",
                    "WindowWidth", "PatientAge", "PatientSex", "ViewPosition", "Modality"]
            print("\nOne DICOM:", {k: str(getattr(ds, k, 'absent'))[:40] for k in keys})
            print("Transfer syntax:", getattr(ds.file_meta, "TransferSyntaxUID", "?"))
            try:
                print("Pixel decode: ok, shape", ds.pixel_array.shape, ds.pixel_array.dtype)
            except Exception as e:
                print("Pixel decode FAILED:", e, "\n  -> pip install pylibjpeg pylibjpeg-libjpeg python-gdcm may be needed")
        except ImportError:
            print("\npydicom is not installed (pip install pydicom)")

    if args.chexmask_csv:
        print("\nCheXmask file:")
        m = pd.read_csv(args.chexmask_csv, nrows=5)
        print("  columns:", list(m.columns))
        full = pd.read_csv(args.chexmask_csv, usecols=lambda c: c in ("ImageID", "Height", "Width"))
        print(f"  rows {len(full)}; sample ids {list(full['ImageID'].head(3))}")
        if "Height" in full:
            print("  image sizes (Height x Width), most common:", Counter(zip(full["Height"], full["Width"])).most_common(3))
        if ids_in_labels:
            raw = set(full["ImageID"].astype(str))
            stem = {Path(x).stem for x in raw}
            print(f"  overlap with label ids: exact {len(raw & ids_in_labels)}, ignoring extension {len(stem & ids_in_labels)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
