"""Step 9b: write a run record so the run can be repeated and checked (reviewers will ask for it).

Usage:
    python scripts/step9b_run_record.py
Writes <work>/report/run_record.json and run_record.md with:
    the date, Python and package versions, the GPU, the random seed, the frozen-model weight files and their SHA-256,
    the fixed thresholds, image and patient counts, SHA-256 of the project code and configuration, and SHA-256 of the
    input tables and of every saved result. Anything that cannot be found is recorded as "unavailable: <reason>".
"""
import argparse
import hashlib
import importlib.metadata as md
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
from shortcut_cxr.config import load_config  # noqa: E402

PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "Pillow", "PyYAML", "torch", "torchvision",
            "torchxrayvision", "scikit-image", "openpyxl", "pydicom"]
MODELS = ["chex", "pc", "mimic_ch"]


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def safe(fn, *a, **k):
    try:
        return fn(*a, **k)
    except Exception as e:                    # the record must never stop a run
        return f"unavailable: {type(e).__name__}: {e}"


def tree_hash(paths) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(str(p.relative_to(ROOT)).encode())
        h.update(sha256(p).encode())
    return h.hexdigest()


def versions() -> dict:
    out = {}
    for p in PACKAGES:
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = "not installed"
    return out


def gpu() -> dict:
    import torch
    return {"cuda_available": bool(torch.cuda.is_available()),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch_cuda": torch.version.cuda}


def weight_files() -> dict:
    out = {}
    base = Path.home() / ".torchxrayvision" / "models_data"
    for m in MODELS:
        hits = sorted(base.glob(f"{m}-densenet121*")) if base.exists() else []
        out[m] = [{"file": p.name, "sha256": sha256(p), "bytes": p.stat().st_size} for p in hits] or "weights not found"
    return out


def thresholds(results: Path) -> dict:
    from shortcut_cxr.masking_summary import load_thresholds
    b = pd.read_csv(results / "baseline_metrics.csv")
    return {m: load_thresholds(b, m) for m in MODELS if (b["model"] == m).any()}


def counts(work: Path) -> dict:
    rows = pd.read_csv(work / "masking" / "rows.csv")
    out = {"analysed_images": int(len(rows)), "analysed_patients": int(rows["patient_id"].nunique()),
           "pa_images": int((rows["view"] == "PA").sum()), "ap_images": int((rows["view"] == "AP").sum())}
    from shortcut_cxr.findings import FINDINGS  # noqa: E402
    for f in FINDINGS:
        out[f"positives_{f}"] = int(rows[f].sum())
    idx = work / "tables" / "nih_eval_index.csv"
    if idx.exists():
        i = pd.read_csv(idx)
        out["index_images"] = {k: int(v) for k, v in i["role"].value_counts().items()}
    return out


def file_hashes(folder: Path, pattern: str) -> dict:
    return {str(p.relative_to(folder)): sha256(p) for p in sorted(folder.glob(pattern)) if p.is_file()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work-dir", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(ROOT, dataset="nih_cxr14")
    work = Path(args.work_dir) if args.work_dir else Path(cfg["paths"]["work_dir"])
    (work / "report").mkdir(parents=True, exist_ok=True)

    code_files = [p for pat in ("src/shortcut_cxr/*.py", "scripts/*.py") for p in ROOT.glob(pat)]
    rec = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0], "platform": platform.platform(),
        "packages": safe(versions), "gpu": safe(gpu),
        "seed": cfg["seed"], "deterministic": cfg["deterministic"], "environment": cfg["environment"],
        "weights": safe(weight_files),
        "thresholds_fixed_on_nih_validation": safe(thresholds, work / "results"),
        "counts": safe(counts, work),
        "code": {"n_files": len(code_files), "tree_sha256": safe(tree_hash, code_files),
                 "configs": safe(file_hashes, ROOT / "configs", "**/*.yaml")},
        "input_tables_sha256": safe(file_hashes, work / "tables", "*.csv"),
        "predictions_sha256": safe(file_hashes, work / "predictions", "*.csv"),
        "masking_files_sha256": safe(file_hashes, work / "masking", "*.*"),
        "results_sha256": safe(file_hashes, work / "results", "*.csv"),
    }
    (work / "report" / "run_record.json").write_text(json.dumps(rec, indent=2, default=str))

    lines = ["# Run record", "", f"Created (UTC): {rec['created_utc']}", f"Python {rec['python']} on {rec['platform']}",
             f"Seed {rec['seed']} (deterministic: {rec['deterministic']})", ""]
    lines.append(f"GPU: {rec['gpu']}")
    lines += ["", "## Packages", ""] + ([f"- {k}: {v}" for k, v in rec["packages"].items()] if isinstance(rec["packages"], dict) else [str(rec["packages"])])
    lines += ["", "## Frozen model weights", ""]
    if isinstance(rec["weights"], dict):
        for m, v in rec["weights"].items():
            lines += [f"- {m}: " + (", ".join(f"{x['file']} (sha256 {x['sha256'][:16]}...)" for x in v) if isinstance(v, list) else v)]
    else:
        lines.append(str(rec["weights"]))
    lines += ["", "## Fixed thresholds (Youden, NIH validation)", "", f"{rec['thresholds_fixed_on_nih_validation']}", "",
              "## Counts", "", f"{rec['counts']}", "", "## Code", "",
              f"{rec['code']['n_files']} files, tree sha256 {rec['code']['tree_sha256']}", ""]
    (work / "report" / "run_record.md").write_text("\n".join(lines))
    print("Run record written:", work / "report" / "run_record.json")
    print(f"  code tree sha256 {str(rec['code']['tree_sha256'])[:16]}... | {len(rec['results_sha256']) if isinstance(rec['results_sha256'], dict) else 0} result files hashed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
