"""Step 10a: Nigerian images -> anonymised 224 x 224 cache, lung/heart regions and quality checks.

Run this on the LOCAL or hospital machine only (Section 3.12). It refuses to run on Kaggle.

Usage:
    python scripts/step10a_nigeria_prepare.py --data-dir /path/to/nigerian_images
    # look at <work>/private/qc_overlays_*.png, optionally edit <work>/tables/nigeria_qc_review.csv, then rerun with
    python scripts/step10a_nigeria_prepare.py --data-dir /path/to/nigerian_images --qc-review <work>/tables/nigeria_qc_review.csv

Writes (work dir = <outputs>/nigeria unless --work-dir):
    private/key.csv                  pseudonym <-> original file name. NEVER share, never put in the thesis.
    private/qc_overlays_*.png        contact sheets of the regions on the patients' images. Keep private.
    cache/nigeria_224_f16.npy        the model-grid images (same preparation as NIH)
    cache/nigeria_regions_224_packed.npy (+ .ok.npy)   lung, cardiac, pleural, thoracic regions
    tables/nigeria_rows.csv          one row per image: pseudonymous ID, patient cluster, view, QC result
    tables/nigeria_qc_review.csv     QC screening result with an empty column `manual_decision` (keep / drop)
    results/nigeria_anonymisation_audit.csv   which identifying DICOM tags were still filled in (counts only)
    results/nigeria_qc_summary.csv
"""
import argparse
import os
import json
import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402
from shortcut_cxr import nigeria as ng  # noqa: E402
from shortcut_cxr.conditions import ok_path, pack_regions  # noqa: E402
from shortcut_cxr.config import EnvironmentNotAllowed, load_config  # noqa: E402
from shortcut_cxr.env import set_seed  # noqa: E402
from shortcut_cxr.models_xrv import prepare_image  # noqa: E402

SIZE = 1024


def overlay_sheets(out_dir: Path, images, regions_list, table, per_page: int = 20):
    """Contact sheets (5 x 4) of every image with its regions: blue lung, red heart, cyan pleural band, yellow thorax."""
    paths = []
    for page, start in enumerate(range(0, len(table), per_page), 1):
        fig, axes = plt.subplots(4, 5, figsize=(15, 12.5))
        for ax in axes.ravel():
            ax.axis("off")
        for ax, k in zip(axes.ravel(), range(start, min(start + per_page, len(table)))):
            r = table.iloc[k]
            ax.imshow(np.asarray(images[k], dtype=np.float32), cmap="gray", vmin=-1024, vmax=1024)
            regs = regions_list[k]
            if regs is not None:
                for name, color in (("lung", "deepskyblue"), ("cardiac", "red"), ("pleural", "cyan"), ("thoracic", "yellow")):
                    if regs[name].any():
                        ax.contour(regs[name].astype(float), levels=[0.5], colors=color, linewidths=0.9)
            ctr = "" if r["ctr"] != r["ctr"] else f" CTR {r['ctr']:.2f}"
            ax.set_title(f"{r['image_id']} {'OK' if r['qc_pass'] else 'CHECK'}{ctr}", fontsize=8,
                         color="black" if r["qc_pass"] else "crimson")
        fig.suptitle("Regions on the model grid: blue lung, red heart, cyan pleural band, yellow thoracic region "
                     "(PRIVATE: contains patient images)", fontsize=10)
        p = out_dir / f"qc_overlays_{page:02d}.png"
        fig.savefig(p, dpi=80, bbox_inches="tight")
        plt.close(fig)
        paths.append(p)
    return paths


def main(argv=None, segment_fn=None, transform=None, dicom_reader=None, dicom_header_reader=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=None, help="folder with the Nigerian images (DICOM, PNG or JPEG), searched recursively")
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--mask-dir", default=None,
                    help="optional folder with your own masks named <original file stem>_lung.png and _heart.png; "
                         "they replace the automatic segmentation for those images")
    ap.add_argument("--qc-review", default=None, help="edited nigeria_qc_review.csv with a manual_decision column")
    ap.add_argument("--no-clean", action="store_true", help="skip the clean-up (largest piece, filled holes) of the masks")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    try:
        cfg = load_config(ROOT, dataset=os.environ.get("STEP10_DATASET", "nigerian_local"))
    except EnvironmentNotAllowed as err:
        print(f"REFUSED: {err}")
        return 2
    set_seed(cfg["seed"], cfg["deterministic"])
    data_dir = Path(args.data_dir) if args.data_dir else Path(cfg["paths"]["data_root"]) / cfg["dataset"]["input_subdir"]
    work = Path(args.work_dir) if args.work_dir else Path(cfg["paths"]["work_dir"]) / "nigeria"
    for sub in ("private", "cache", "tables", "results"):
        (work / sub).mkdir(parents=True, exist_ok=True)

    files = ng.list_images(data_dir)
    if args.limit:
        files = files[:args.limit]
    if not files:
        print(f"No images found below {data_dir}")
        return 1
    salt_file = work / "private" / "salt.txt"
    if not salt_file.exists():
        salt_file.write_text(secrets.token_hex(16))
    salt = salt_file.read_text().strip()
    ids = ng.pseudonyms(len(files))
    print(f"=== Step 10a: {len(files)} files in {data_dir} ===")

    # ---- read, audit, convert, cache
    raw_store, metas, unreadable, keep_idx, cached = [], [], [], [], []
    for i, f in enumerate(files):
        try:
            raw, meta = ng.read_one(f, SIZE, salt, dicom_reader, dicom_header_reader)
        except Exception as e:  # noqa: BLE001
            unreadable.append((ids[i], type(e).__name__))
            continue
        keep_idx.append(i)
        meta["image_id"] = ids[i]
        meta["patient_id"] = meta["patient_key"] or ids[i]
        metas.append(meta)
        raw_store.append(raw)
        cached.append(prepare_image(raw.astype(np.float32), transform=transform)[0].astype(np.float16))
    if unreadable:
        print(f"WARNING: {len(unreadable)} files could not be read and are left out: {unreadable[:5]}")
    n_ok = len(raw_store)
    if n_ok == 0:
        print("No readable images.")
        return 1
    np.save(work / "cache" / "nigeria_224_f16.npy", np.stack(cached))
    images = np.load(work / "cache" / "nigeria_224_f16.npy", mmap_mode="r")
    keys = pd.DataFrame({"image_id": [m["image_id"] for m in metas],
                         "original_file": [str(files[i].relative_to(data_dir)) for i in keep_idx]})
    keys.to_csv(work / "private" / "key.csv", index=False)
    print(f"Converted {n_ok} images. The pseudonym key is in {work / 'private' / 'key.csv'} (keep it private).")

    # ---- anonymisation audit (counts only)
    meta_df = pd.DataFrame(metas)
    is_dcm = meta_df["source_format"] == "dicom"
    audit = []
    for tag in ng.IDENTIFYING_TAGS:
        col = f"has_{tag}"
        audit.append(dict(tag=tag, n_dicom_files=int(is_dcm.sum()),
                          n_filled=int(meta_df.loc[is_dcm, col].sum()) if col in meta_df and is_dcm.any() else 0))
    audit = pd.DataFrame(audit)
    audit["share_filled"] = audit["n_filled"] / audit["n_dicom_files"].replace(0, np.nan)
    audit.to_csv(work / "results" / "nigeria_anonymisation_audit.csv", index=False)
    risky = audit[audit["n_filled"] > 0]
    print(f"\nAnonymisation audit: {int(is_dcm.sum())} DICOM files, {n_ok - int(is_dcm.sum())} other files.")
    if len(risky):
        print("  Identifying DICOM tags still filled in (the pipeline never writes them to any output):")
        print(risky.to_string(index=False))
        print("  -> Report this in Section 3.12, and make sure the folder itself stays on the controlled machine.")
    elif is_dcm.any():
        print("  No identifying DICOM tags are filled in.")
    print("  Burned-in text on the image itself cannot be audited automatically: look at the overlay sheets.")

    # ---- segmentation
    if segment_fn is None and not args.mask_dir:
        import torch
        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"\nLoading the segmentation network (TorchXRayVision PSPNet, ChestX-Det) on {device} ...")
        segment_fn = ng.load_pspnet(device)
    packed = np.lib.format.open_memmap(str(work / "cache" / "nigeria_regions_224_packed.npy"), mode="w+",
                                       dtype=np.uint8, shape=(n_ok, 4, ng.GRID, ng.GRID // 8))
    ok = np.zeros(n_ok, dtype=bool)
    regions_list, qc_rows, source = [], [], []
    for k in range(n_ok):
        stem = Path(files[keep_idx[k]]).stem
        lung_f = Path(args.mask_dir) / f"{stem}_lung.png" if args.mask_dir else None
        heart_f = Path(args.mask_dir) / f"{stem}_heart.png" if args.mask_dir else None
        if lung_f is not None and lung_f.exists() and heart_f.exists():
            def load(p):
                with Image.open(p) as im:
                    return np.asarray(im.convert("L").resize((SIZE, SIZE), Image.NEAREST)) > 0
            lung, heart = load(lung_f), load(heart_f)
            left, right = lung.copy(), lung.copy()
            left[:, SIZE // 2:] = False
            right[:, :SIZE // 2] = False
            source.append("manual")
        else:
            if segment_fn is None:
                raise RuntimeError(f"no mask for {stem} and no segmentation network")
            left, right, heart = segment_fn(raw_store[k])
            source.append("network")
        l224, r224, h224 = ng.segment_to_grid(left, right, heart, clean=not args.no_clean and source[-1] == "network")
        regs = ng.regions_from_masks(l224, r224, h224)
        packed[k] = pack_regions(regs)
        ok[k] = True
        regions_list.append(regs)
        qc_rows.append(ng.region_qc(l224, r224, h224, regs))
    packed.flush()
    np.save(ok_path(work / "cache" / "nigeria_regions_224_packed.npy"), ok)

    # ---- quality table, optional manual decisions
    qc = pd.DataFrame(qc_rows)
    keep_cols = [c for c in ["image_id", "patient_id", "view", "source_format", "orig_rows", "orig_cols",
                             "Modality", "Manufacturer"] if c in meta_df]
    table = pd.concat([meta_df[keep_cols], qc], axis=1)
    table["segmentation"] = source
    table.insert(0, "pos", np.arange(n_ok))
    table["manual_decision"] = ""
    if args.qc_review:
        rev = pd.read_csv(args.qc_review, keep_default_na=False)
        rev = rev.set_index("image_id")["manual_decision"].astype(str).str.strip().str.lower()
        table["manual_decision"] = table["image_id"].map(rev).fillna("")
        bad = set(table["manual_decision"]) - {"", "keep", "drop"}
        if bad:
            raise ValueError(f"manual_decision must be keep, drop or empty; found {bad}")
    table["use_for_masking"] = ((table["qc_pass"] | (table["manual_decision"] == "keep"))
                                & (table["manual_decision"] != "drop"))
    table.to_csv(work / "tables" / "nigeria_rows.csv", index=False)
    table[["image_id", "qc_pass", "qc_reason", "ctr", "lung_frac", "heart_frac", "manual_decision"]].to_csv(
        work / "tables" / "nigeria_qc_review.csv", index=False)

    summary = pd.DataFrame([dict(
        n_images=n_ok, n_qc_pass=int(table["qc_pass"].sum()), n_manual_keep=int((table["manual_decision"] == "keep").sum()),
        n_manual_drop=int((table["manual_decision"] == "drop").sum()), n_used=int(table["use_for_masking"].sum()),
        n_manual_masks=int(sum(s == "manual" for s in source)),
        ctr_median=float(np.nanmedian(table["ctr"])), ctr_q25=float(np.nanpercentile(table["ctr"], 25)),
        ctr_q75=float(np.nanpercentile(table["ctr"], 75)), lung_frac_median=float(table["lung_frac"].median()),
        heart_frac_median=float(table["heart_frac"].median()),
        n_pa=int((table["view"] == "PA").sum()), n_ap=int((table["view"] == "AP").sum()),
        n_view_unknown=int((table["view"] == "unknown").sum()))])
    summary.to_csv(work / "results" / "nigeria_qc_summary.csv", index=False)

    sheets = overlay_sheets(work / "private", images, regions_list, table)
    print(f"\nSegmentation quality screening: {int(table['qc_pass'].sum())} of {n_ok} pass; "
          f"{int(table['use_for_masking'].sum())} will be used for the region-based analyses.")
    for r in table[~table["qc_pass"]].itertuples():
        print(f"  CHECK {r.image_id}: {r.qc_reason}")
    print(f"Overlay sheets ({len(sheets)}): {work / 'private'}  <- LOOK AT THEM before continuing")
    print("To overrule the screening, fill manual_decision (keep / drop) in tables/nigeria_qc_review.csv and rerun with --qc-review.")
    (work / "tables" / "nigeria_prepare_config.json").write_text(json.dumps(
        dict(args=vars(args), n_images=n_ok, seed=cfg["seed"], qc_limits={k: list(v) if isinstance(v, tuple) else v
                                                                          for k, v in ng.QC_LIMITS.items()}), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
