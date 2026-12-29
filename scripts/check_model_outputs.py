"""Check that each frozen model's Cardiomegaly (and Pneumonia, Consolidation, Effusion) outputs are the right ones.

For every model it scores a random sample of NIH test images, then computes the AUROC of EVERY one of the
model's raw outputs against each NIH label. If the output we read for a finding is the right one, it should
be at or near the top of that finding's column; a much better-scoring different output would mean a mapping
or label-name problem. Raw outputs are used (AUROC does not change under the sigmoid).

Usage:
    python scripts/check_model_outputs.py                 # 8000 random test images (about 1 minute per model)
    python scripts/check_model_outputs.py --limit 24000
Writes <work>/results/output_check_<model>.csv and prints the table for the three target findings.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from shortcut_cxr.stats import _structural_components  # noqa: E402

from shortcut_cxr.findings import FINDINGS as LABELS, SPEC  # noqa: E402
EXPECTED = {f: tuple(SPEC[f]["raw"]) for f in LABELS}


def output_auroc_matrix(raw: np.ndarray, pathologies, labels: pd.DataFrame) -> pd.DataFrame:
    """AUROC of every output (rows) against every label column (columns). NaN outputs (untrained) stay NaN."""
    out = {}
    for lab in labels.columns:
        y = labels[lab].to_numpy().astype(bool)
        col = []
        for k in range(raw.shape[1]):
            s = raw[:, k]
            col.append(np.nan if (np.isnan(s).any() or y.all() or not y.any() or np.ptp(s) == 0)
                       else _structural_components(y, s)[0])
        out[lab] = col
    return pd.DataFrame(out, index=list(pathologies))


def verdict(matrix: pd.DataFrame, finding: str, tolerance: float = 0.02) -> str:
    """'ok' when the output(s) we read are within `tolerance` of the best-scoring output for that finding."""
    col = matrix[finding].dropna()
    ours = max(col[n] for n in EXPECTED[finding] if n in col.index)
    best_name, best = col.idxmax(), col.max()
    if best - ours <= tolerance:
        return f"ok (ours {ours:.3f}, best output {best_name} {best:.3f})"
    return f"CHECK: {best_name} scores {best:.3f} but the output we read scores {ours:.3f}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", nargs="+", default=["chex", "pc", "mimic_ch"])
    ap.add_argument("--limit", type=int, default=8000, help="random sample of eligible test images")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--min-dice", type=float, default=0.7)
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--cache-dir", default=None)
    args = ap.parse_args(argv)

    import torch
    from shortcut_cxr.cache import open_cache
    from shortcut_cxr.conditions import ok_path
    from shortcut_cxr.config import load_config
    cfg = load_config(ROOT, dataset="nih_cxr14")
    work_dir = Path(args.work_dir) if args.work_dir else Path(cfg["paths"]["work_dir"])
    cache_dir = Path(args.cache_dir) if args.cache_dir else (
        Path("/kaggle/temp") if Path("/kaggle/temp").exists() and (Path("/kaggle/temp") / "nih_224_f16.npy").exists()
        else work_dir / "cache")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    index = pd.read_csv(work_dir / "tables" / "nih_eval_index.csv").merge(
        pd.read_csv(work_dir / "tables" / "nih_dice.csv"), on="image_id", how="left")
    images = open_cache(cache_dir / "nih_224_f16.npy")
    ok = np.load(ok_path(cache_dir / "regions_224_packed.npy")) if (cache_dir / "regions_224_packed.npy").exists() \
        else np.ones(len(index), dtype=bool)
    eligible = index[(index["role"] == "test") & (index["dice_mean"] >= args.min_dice) & ok]
    if len(eligible) > args.limit:
        eligible = eligible.sample(args.limit, random_state=cfg["seed"]).sort_index()
    rows = eligible.index.to_numpy()
    labels = eligible[LABELS].reset_index(drop=True)
    print(f"=== Output check on {len(rows)} test images ({int(labels['cardiomegaly'].sum())} cardiomegaly positives) ===")

    import torchxrayvision as xrv
    (work_dir / "results").mkdir(parents=True, exist_ok=True)
    problems = 0
    for name in args.weights:
        model = xrv.models.DenseNet(weights=f"densenet121-res224-{name}").to(device).eval()
        model.op_threshs = None
        outs = []
        with torch.no_grad():
            for b in range(0, len(rows), args.batch_size):
                x = torch.from_numpy(np.asarray(images[rows[b:b + args.batch_size]], dtype=np.float32))[:, None].to(device)
                outs.append(model(x).cpu().numpy())
        raw = np.concatenate(outs)
        mat = output_auroc_matrix(raw, model.pathologies, labels)
        mat.to_csv(work_dir / "results" / f"output_check_{name}.csv")
        print(f"\n[{name}] AUROC of every output against each NIH label (rows sorted by cardiomegaly AUROC)")
        print(mat.sort_values("cardiomegaly", ascending=False).round(3).head(8).to_string())
        for f in LABELS:
            v = verdict(mat, f)
            problems += v.startswith("CHECK")
            print(f"  {f:<24} {v}")
    print("\nResult:", "all outputs are the right ones" if not problems else f"{problems} finding(s) to look at")
    return 0


if __name__ == "__main__":
    sys.exit(main())
