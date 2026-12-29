"""Step 10b: run the SAME frozen models, masking conditions and Grad-CAM on the Nigerian images.

Nothing is retrained and no threshold is refitted: the thresholds are the NIH validation thresholds fixed in
Step 3 (configs/nih_fixed_thresholds.json, copied from the NIH run record). Local machine only (Section 3.12).

Usage:
    python scripts/step10b_nigeria_run.py
    python scripts/step10b_nigeria_run.py --skip-gradcam          # masking only
    python scripts/step10b_nigeria_run.py --placements 3 --alt-fills   # lighter run (no extra fills)

Reads  <work>/cache, <work>/tables/nigeria_rows.csv   (made by step10a)
Writes <work>/predictions/nigeria_<model>_baseline.csv
       <work>/masking/ (same layout as NIH: main_/fills_/controls_<model>.npz, passes_*.csv, rows.csv)
       <work>/results/nigeria_gradcam_per_image.csv, nigeria_weights_check.csv, nigeria_run_record.json
"""
import argparse
import os
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from shortcut_cxr.cache import open_cache, predict_from_cache  # noqa: E402
from shortcut_cxr.conditions import ConditionMasks, ok_path, unpack_regions  # noqa: E402
from shortcut_cxr.config import EnvironmentNotAllowed, load_config  # noqa: E402
from shortcut_cxr.env import collect_versions, set_seed  # noqa: E402
from shortcut_cxr.experiments import (  # noqa: E402
    alt_passes, assemble_phase, baseline_check, control_passes, main_passes, run_phase)
from shortcut_cxr.fills import DEFAULT_SIGMA  # noqa: E402
from shortcut_cxr.models_xrv import SCORE_COLUMNS  # noqa: E402
from shortcut_cxr.regions import TARGET_REGION  # noqa: E402

from shortcut_cxr.findings import FINDINGS, load_fixed_thresholds, default_thresholds_path  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_weights(models, reference: dict, search_dir: Path) -> pd.DataFrame:
    """Are the weight files used here the same files (SHA-256) as in the NIH run?"""
    rows = []
    for m in models:
        ref = reference.get(m, {})
        found = list(search_dir.rglob(ref.get("file", "__none__"))) if search_dir.exists() else []
        if not found:
            rows.append(dict(model=m, file=ref.get("file", ""), status="NOT FOUND", sha256=""))
            continue
        digest = sha256_file(found[0])
        rows.append(dict(model=m, file=ref.get("file", ""), sha256=digest,
                         status="MATCH" if digest == ref.get("sha256") else "MISMATCH"))
    return pd.DataFrame(rows)


def load_frozen(weights: str, device: str):
    import torchxrayvision as xrv
    model = xrv.models.DenseNet(weights=f"densenet121-res224-{weights}").to(device).eval()
    model.op_threshs = None            # raw logits, exactly as in Steps 2 to 7
    return model


def gradcam_all(weights, images, regions, table, rows, device, batch_size, thresholds, baseline_scores):
    """Grad-CAM for every used image, model and finding (the Step 7 computation, unchanged)."""
    import torch
    from shortcut_cxr.attribution import attribution_metrics, cam_from_parts, check_forward_matches, forward_parts, select_unit
    frames = []
    for name in weights:
        model = load_frozen(name, device)
        paths = list(model.pathologies)
        first = torch.from_numpy(np.asarray(images[rows[:16]], dtype=np.float32))[:, None].to(device)
        print(f"  [{name}] Grad-CAM forward pass matches the model: max |difference| "
              f"{check_forward_matches(model, first):.2e}", flush=True)
        for start in range(0, len(rows), batch_size):
            rb = rows[start:start + batch_size]
            x = torch.from_numpy(np.asarray(images[rb], dtype=np.float32))[:, None].to(device)
            a, logits = forward_parts(model, x)
            regs = unpack_regions(np.asarray(regions[rb]))
            nonanat = ~regs["thoracic"]
            for finding in FINDINGS:
                unit, unit_name = select_unit(logits, paths, finding)
                cam = cam_from_parts(a, logits, unit).cpu().numpy()
                m = attribution_metrics(cam, regs[TARGET_REGION[finding]], nonanat)
                sub = table.iloc[rb]
                score = baseline_scores[name][finding][rb]
                frames.append(pd.DataFrame({
                    "model": name, "finding": finding, "pos": rb, "image_id": sub["image_id"].to_numpy(),
                    "patient_id": sub["patient_id"].to_numpy(), "view": sub["view"].to_numpy(),
                    "score": score, "flagged": (score >= thresholds[name][finding]).astype(int),
                    "output_unit": unit_name, **m}))
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    return pd.concat(frames, ignore_index=True)


def main(argv=None, load_models_fn=None) -> int:
    from shortcut_cxr.experiments import TimeBudgetReached
    try:
        return _main(argv, load_models_fn)
    except TimeBudgetReached as e:
        print(f"\nPAUSED: {e}. Finished pieces are saved; run this step again (with this output attached) to continue.")
        return 75


def _main(argv=None, load_models_fn=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", nargs="+", default=["chex", "pc", "mimic_ch"])
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--thresholds", default=default_thresholds_path(ROOT))
    ap.add_argument("--placements", type=int, default=5, help="random-control placements per image (black fill)")
    ap.add_argument("--control-placements", type=int, default=3)
    ap.add_argument("--alt-fills", nargs="*", default=["mean_grey", "blur"],
                    help="extra fills for the robustness check (give no value to skip them)")
    ap.add_argument("--sigma", type=float, default=DEFAULT_SIGMA)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--shard-size", type=int, default=400, help="images per saved piece (a stopped run continues from the last piece)")
    ap.add_argument("--max-hours", type=float, default=None,
                    help="stop cleanly (exit code 75) after the piece that passes this running time; run again to continue")
    ap.add_argument("--skip-gradcam", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--xrv-cache", default=str(Path.home() / ".torchxrayvision"),
                    help="folder where the library stored the weight files (for the SHA-256 check)")
    args = ap.parse_args(argv)

    try:
        cfg = load_config(ROOT, dataset=os.environ.get("STEP10_DATASET", "nigerian_local"))
    except EnvironmentNotAllowed as err:
        print(f"REFUSED: {err}")
        return 2
    set_seed(cfg["seed"], cfg["deterministic"])
    work = Path(args.work_dir) if args.work_dir else Path(cfg["paths"]["work_dir"]) / "nigeria"
    ref = load_fixed_thresholds(args.thresholds)
    thresholds = ref["thresholds"]
    table = pd.read_csv(work / "tables" / "nigeria_rows.csv", keep_default_na=False)
    images = open_cache(work / "cache" / "nigeria_224_f16.npy")
    region_file = work / "cache" / "nigeria_regions_224_packed.npy"
    regions = open_cache(region_file)
    if len(table) != len(images):
        raise ValueError("nigeria_rows.csv and the image cache have different lengths: rerun step10a")
    used = table[table["use_for_masking"].astype(str).str.lower().isin(["true", "1"])]
    rows = used["pos"].to_numpy().astype(np.int64)
    print(f"=== Step 10b: {len(table)} images, {len(rows)} used for the region-based analyses, models {args.weights} ===")

    device = args.device
    if device is None:
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"
    if load_models_fn is None:
        from shortcut_cxr.models_xrv import make_torch_predict_fn
        load_models_fn = lambda ws, dev: {w: make_torch_predict_fn(w, dev) for w in ws}  # noqa: E731
    models = load_models_fn(args.weights, device)
    out_res, out_pred, out_mask = work / "results", work / "predictions", work / "masking"
    for d in (out_res, out_pred, out_mask):
        d.mkdir(parents=True, exist_ok=True)

    wcheck = check_weights(args.weights, ref.get("weights", {}), Path(args.xrv_cache))
    wcheck.to_csv(out_res / "nigeria_weights_check.csv", index=False)
    print("\nFrozen weights compared with the NIH run (SHA-256):")
    print(wcheck.to_string(index=False))

    # ---- baseline predictions for every image
    baseline_scores = {}
    for name, (predict_fn, pathologies) in models.items():
        preds = predict_from_cache(images, predict_fn, pathologies)
        pd.concat([table[["image_id"]], preds], axis=1).to_csv(out_pred / f"nigeria_{name}_baseline.csv", index=False)
        bad = preds[SCORE_COLUMNS].isna().any().any() or ((preds[SCORE_COLUMNS] < 0) | (preds[SCORE_COLUMNS] > 1)).any().any()
        if bad:
            raise ValueError(f"[{name}] scores are missing or outside 0..1")
        baseline_scores[name] = {f: preds[f].to_numpy() for f in FINDINGS}
        flags = {f: float((preds[f] >= thresholds[name][f]).mean()) for f in FINDINGS}
        print(f"[{name}] {len(preds)} images scored; share above the fixed NIH threshold: "
              + ", ".join(f"{f} {v:.2f}" for f, v in flags.items()))

    # ---- masking experiments (rows = images with usable regions)
    problems = []
    used.assign(pos=rows)[["pos", "image_id", "patient_id", "view"]].to_csv(out_mask / "rows.csv", index=False)
    masker = ConditionMasks(regions, images, seed=cfg["seed"])
    shard_dir = out_mask / "shards"
    # Finished shards are kept for a re-start only when they belong to exactly this image set and these findings.
    key = hashlib.sha256((",".join(map(str, used["image_id"])) + "|" + ",".join(FINDINGS)).encode()).hexdigest()
    marker = shard_dir / "images.sha256"
    if shard_dir.exists() and not (marker.exists() and marker.read_text() == key):
        for stale in shard_dir.glob("*.npz"):
            stale.unlink()                 # another image set or list of findings: recompute
    shard_dir.mkdir(parents=True, exist_ok=True)
    marker.write_text(key)
    (out_mask / "findings.json").write_text(json.dumps(list(FINDINGS)))
    common = dict(masker=masker, images=images, models=models, shard_dir=shard_dir, shard_size=args.shard_size,
                  batch_size=args.batch_size, sigma=args.sigma,
                  stop_at=None if args.max_hours is None else time.time() + 3600 * args.max_hours)
    passes = main_passes(args.placements)
    print(f"\nMain phase: {len(passes)} passes on {len(rows)} images")
    run_phase("main", rows, passes, **common)
    paths = assemble_phase("main", rows, passes, list(models), shard_dir, out_mask)
    for name, p in paths.items():
        with np.load(p) as z:
            diff = baseline_check(z["scores"], rows, out_pred / f"nigeria_{name}_baseline.csv", passes)
        print(f"  [{name}] baseline pass vs the direct baseline predictions: max abs difference {diff:.2e}")
        if diff > 1e-3:
            problems.append(f"{name}: baseline pass differs by {diff:.2e}")
    if args.control_placements > 0:
        passes = control_passes(args.control_placements)
        print(f"\nControl phase: {len(passes)} passes")
        run_phase("controls", rows, passes, **common)
        assemble_phase("controls", rows, passes, list(models), shard_dir, out_mask)
    if args.alt_fills:
        passes = alt_passes(args.alt_fills, args.placements)
        print(f"\nFill phase ({', '.join(args.alt_fills)}): {len(passes)} passes")
        run_phase("fills", rows, passes, **common)
        assemble_phase("fills", rows, passes, list(models), shard_dir, out_mask)

    # ---- Grad-CAM
    if not args.skip_gradcam:
        print("\nGrad-CAM ...")
        per_image = gradcam_all(args.weights, images, regions, table, rows, device, args.batch_size, thresholds,
                                baseline_scores)
        per_image.to_csv(out_res / "nigeria_gradcam_per_image.csv", index=False)
        print(f"Saved {len(per_image)} rows: {out_res / 'nigeria_gradcam_per_image.csv'}")

    record = dict(seed=cfg["seed"], device=device, packages=collect_versions(), n_images=int(len(table)),
                  n_used=int(len(rows)), models=args.weights, thresholds=thresholds,
                  weights_check=wcheck.to_dict("records"), nih_package_versions=ref.get("nih_packages"),
                  placements=args.placements, control_placements=args.control_placements, alt_fills=args.alt_fills,
                  image_cache_sha256=sha256_file(work / "cache" / "nigeria_224_f16.npy"), problems=problems)
    (out_res / "nigeria_run_record.json").write_text(json.dumps(record, indent=2))
    print("\nChecks:", "ALL PASSED" if not problems else problems)
    if (wcheck["status"] == "MISMATCH").any():
        print("WARNING: some weight files differ from the NIH run. Do not report this as the identical frozen pipeline.")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
