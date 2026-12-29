"""Build nigerian_labels.csv from images that were sorted into one folder per finding.

    data/nigerian_cxr/
        pneumonia/      (any name containing "pneum" or "consol")
        cardiomegaly/   (any name containing "cardio")
        effusion/       (any name containing "effus")

Usage:
    python scripts/make_nigeria_labels_from_folders.py --data-dir data/nigerian_cxr --out nigerian_labels.csv
    # folder names that are not recognised:  --map heart_big=cardiomegaly wet_lung=pleural_effusion

DESIGN WARNING (one-vs-rest): a folder only tells you that an image HAS its finding. With --others negative (default) an
image in another folder is treated as negative for that finding. That is an assumption, not an observation: a patient in the
cardiomegaly folder may also have an effusion. Sensitivity is then fair, specificity and AUROC are approximate, and
prevalence / calibration are meaningless (the folders were built to have equal sizes). Use --others unknown to leave those
labels empty (then no AUROC is possible, only sensitivity at the fixed thresholds).

Identical files in two folders (same bytes) are labelled positive for both findings. Remove such duplicates from the data
folder before running step10a, or the same image is analysed twice.
"""
import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
from shortcut_cxr.nigeria import list_images  # noqa: E402

FINDINGS = ["pneumonia_consolidation", "cardiomegaly", "pleural_effusion"]
KEYWORDS = {"pneum": "pneumonia_consolidation", "consol": "pneumonia_consolidation", "cardio": "cardiomegaly",
            "effus": "pleural_effusion"}


def folder_to_finding(name: str, explicit: dict):
    if name in explicit:
        return explicit[name]
    low = name.lower()
    for k, v in KEYWORDS.items():
        if k in low:
            return v
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", default="nigerian_labels.csv")
    ap.add_argument("--map", nargs="*", default=[], help="folder=finding pairs for folder names that are not recognised")
    ap.add_argument("--others", choices=["negative", "unknown"], default="negative")
    args = ap.parse_args(argv)

    explicit = dict(m.split("=", 1) for m in args.map)
    bad = [v for v in explicit.values() if v not in FINDINGS]
    if bad:
        raise SystemExit(f"--map targets must be one of {FINDINGS}; got {bad}")
    data = Path(args.data_dir)
    rows, skipped, unknown_folders = [], 0, set()
    for p in list_images(data):
        rel = p.relative_to(data)
        if len(rel.parts) < 2:
            skipped += 1
            continue
        folder = rel.parts[0]
        finding = folder_to_finding(folder, explicit)
        if finding is None:
            unknown_folders.add(folder)
            continue
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        rows.append(dict(file=rel.as_posix(), source_folder=folder, finding=finding, sha=digest))
    if unknown_folders:
        raise SystemExit(f"Folders not recognised: {sorted(unknown_folders)}. Use --map folder=finding.")
    if skipped:
        print(f"WARNING: {skipped} files sit directly in {data} (not in a finding folder) and are left out of the labels file.")
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("No images found inside sub-folders.")

    dup_groups = df.groupby("sha").filter(lambda g: g["source_folder"].nunique() > 1)
    out = pd.DataFrame({"file": df["file"], "source_folder": df["source_folder"]})
    base = 0 if args.others == "negative" else float("nan")
    for f in FINDINGS:
        out[f] = base
        out.loc[df["finding"] == f, f] = 1
    # an identical image in several folders is positive for all of them
    for sha, g in dup_groups.groupby("sha"):
        for f in set(g["finding"]):
            out.loc[g.index, f] = 1
    out.to_csv(args.out, index=False)

    print(f"Wrote {args.out}: {len(out)} images")
    print(df.groupby(["source_folder", "finding"]).size().rename("n_images").to_string())
    if len(dup_groups):
        print(f"WARNING: {dup_groups['sha'].nunique()} images ({len(dup_groups)} files) occur in more than one folder. "
              "They are labelled positive for each folder's finding; delete the extra copies before step10a.")
    if args.others == "negative":
        print("NOTE: images in other folders are ASSUMED negative for each finding (one-vs-rest). Report this in Section 3.5 / 4.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
