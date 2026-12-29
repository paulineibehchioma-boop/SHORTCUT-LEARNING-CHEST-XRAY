"""Step 7: Grad-CAM attribution for every model, finding and test image (Section 3.9).

Usage:
    python scripts/step7_gradcam.py --limit 300      # quick trial (the same first 300 images as the Step 6 trial)
    python scripts/step7_gradcam.py                  # every eligible NIH test image

Writes (in <work>/results and <work>/figures):
    gradcam_per_image.csv   A_inside, A_outside, E_target, E_outside for every image x model x finding
    gradcam_summary.csv     distribution per model x finding x (positives / negatives / all)
    gradcam_examples_<model>.png
The frozen models are never changed. About 2 to 5 minutes per model for the full test set on a T4.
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
from shortcut_cxr.attribution import (  # noqa: E402
    select_unit,
    attribution_metrics, cam_from_parts, check_forward_matches, forward_parts, summarise_attribution)
from shortcut_cxr.cache import open_cache  # noqa: E402
from shortcut_cxr.conditions import FINDINGS, ok_path, unpack_regions  # noqa: E402
from shortcut_cxr.config import load_config  # noqa: E402
from shortcut_cxr.env import set_seed  # noqa: E402
from shortcut_cxr.regions import TARGET_REGION  # noqa: E402

from shortcut_cxr.findings import FINDINGS as LABELS, grid  # noqa: E402


def load_frozen(weights: str, device: str):
    import torchxrayvision as xrv
    model = xrv.models.DenseNet(weights=f"densenet121-res224-{weights}").to(device).eval()
    model.op_threshs = None            # raw logits, exactly as in Steps 2 to 6
    return model


def examples_figure(path, model_name, examples, images, regions, index):
    fig, axes = plt.subplots(len(LABELS), 4, figsize=(13, 3.4 * len(LABELS)))
    for r, finding in enumerate(LABELS):
        items = examples.get(finding, [])
        for c in range(4):
            ax = axes[r, c]
            ax.axis("off")
            if c >= len(items):
                continue
            pos, cam = items[c]
            ax.imshow(np.asarray(images[pos], dtype=np.float32), cmap="gray", vmin=-1024, vmax=1024)
            ax.imshow(cam.astype(np.float32), cmap="jet", alpha=0.40, vmin=0, vmax=1)
            regs = unpack_regions(np.asarray(regions[pos]))
            ax.contour(regs[TARGET_REGION[finding]], levels=[0.5], colors="white", linewidths=1.2)
            ax.contour(regs["thoracic"], levels=[0.5], colors="yellow", linewidths=0.8, linestyles="--")
            ax.set_title(f"{finding}\n{index.loc[pos, 'image_id']}", fontsize=8)
    fig.suptitle(f"Grad-CAM, model {model_name}: positive images (white = target region, yellow dashed = thoracic region)")
    fig.savefig(path, dpi=80, bbox_inches="tight")
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", nargs="+", default=["chex", "pc", "mimic_ch"])
    ap.add_argument("--limit", type=int, default=None, help="quick trial: only the first N eligible test images")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--min-dice", type=float, default=0.7)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--examples", type=int, default=4, help="positive images drawn per finding for the figure")
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--cache-dir", default=None)
    args = ap.parse_args(argv)

    import torch
    cfg = load_config(ROOT, dataset="nih_cxr14")
    work_dir = Path(args.work_dir) if args.work_dir else Path(cfg["paths"]["work_dir"])
    cache_dir = Path(args.cache_dir) if args.cache_dir else (
        Path("/kaggle/temp") if Path("/kaggle/temp").exists() and (Path("/kaggle/temp") / "nih_224_f16.npy").exists()
        else work_dir / "cache")
    out_dir, fig_dir = work_dir / "results", work_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    set_seed(cfg["seed"], cfg["deterministic"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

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
    print(f"=== Step 7: Grad-CAM on {len(rows)} test images, models {args.weights}, device {device} ===")

    rng = np.random.default_rng(cfg["seed"])
    wanted = {}
    for f in LABELS:
        pos_rows = eligible.index[eligible[f] == 1].to_numpy()
        wanted[f] = set(rng.choice(pos_rows, size=min(args.examples, len(pos_rows)), replace=False).tolist()) \
            if len(pos_rows) else set()

    frames = []
    for name in args.weights:
        model = load_frozen(name, device)
        paths = list(model.pathologies)
        first = torch.from_numpy(np.asarray(images[rows[:16]], dtype=np.float32))[:, None].to(device)
        diff = check_forward_matches(model, first)
        print(f"\n[{name}] Grad-CAM forward pass matches the model: max |difference| {diff:.2e}", flush=True)

        t0, parts, examples = time.time(), [], {f: [] for f in LABELS}
        for start in range(0, len(rows), args.batch_size):
            rb = rows[start:start + args.batch_size]
            x = torch.from_numpy(np.asarray(images[rb], dtype=np.float32))[:, None].to(device)
            a, logits = forward_parts(model, x)
            regs = unpack_regions(np.asarray(regions[rb]))
            nonanat = ~regs["thoracic"]
            for finding in LABELS:
                unit, unit_name = select_unit(logits, paths, finding)
                cam = cam_from_parts(a, logits, unit).cpu().numpy()
                m = attribution_metrics(cam, regs[TARGET_REGION[finding]], nonanat)
                sub = eligible.loc[rb]
                parts.append(pd.DataFrame({
                    "model": name, "finding": finding, "pos": rb, "image_id": sub["image_id"].to_numpy(),
                    "patient_id": sub["patient_id"].to_numpy(), "view": sub["view"].to_numpy(),
                    "label": sub[finding].to_numpy(), "output_unit": unit_name, **m}))
                for k, pos in enumerate(rb):
                    if int(pos) in wanted[finding]:
                        examples[finding].append((int(pos), cam[k].astype(np.float16)))
            if (start // args.batch_size) % 40 == 0:
                print(f"  [{name}] {min(start + args.batch_size, len(rows))} / {len(rows)} "
                      f"({time.time() - t0:.0f} s)", flush=True)
        frames.extend(parts)
        examples_figure(fig_dir / f"gradcam_examples_{name}.png", name, examples, images, regions, index)
        print(f"[{name}] done in {(time.time() - t0) / 60:.1f} min", flush=True)
        del model
        torch.cuda.empty_cache()

    per_image = pd.concat(frames, ignore_index=True)
    per_image.to_csv(out_dir / "gradcam_per_image.csv", index=False)
    summary = summarise_attribution(per_image, boot=args.boot, seed=cfg["seed"])
    summary.to_csv(out_dir / "gradcam_summary.csv", index=False)

    pos = summary[summary["sample"] == "positives"]
    print("\nPositive images: share of Grad-CAM mass inside the target region (A_inside, %) and enrichment")
    show = pos[["model", "finding", "n_images", "target_area_mean", "A_inside_median", "E_target_median",
                "share_E_target_gt1", "A_outside_median", "E_outside_median", "share_E_outside_gt1"]]
    print(show.round(3).to_string(index=False))
    print("\nSaved:", out_dir / "gradcam_per_image.csv", "|", out_dir / "gradcam_summary.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
