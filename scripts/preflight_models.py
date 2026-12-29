"""Quick check (about 2 minutes) BEFORE the long run: does every frozen model have the outputs each finding needs?

It loads the three models, prints which of their outputs are used for each finding, runs one tiny test image through
each model, and stops with a plain message if an output is missing or empty (NaN). Run it first, so a problem shows up
in minutes and not after the image cache has been built.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
from shortcut_cxr.findings import FINDINGS, SPEC, available_raw, raw_column  # noqa: E402
from shortcut_cxr.models_xrv import raw_from_outputs, scores_from_raw  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", nargs="+", default=["chex", "pc", "mimic_ch"])
    args = ap.parse_args(argv)
    from shortcut_cxr.models_xrv import make_torch_predict_fn
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        device = "cpu"
    problems = []
    rng = np.random.default_rng(0)
    x = rng.normal(0, 300, size=(2, 1, 224, 224)).astype(np.float32)
    for w in args.weights:
        predict_fn, paths = make_torch_predict_fn(w, device)
        have = [p for p in paths if p]
        print(f"\n[{w}] outputs with a name ({len(have)}): {', '.join(have)}")
        try:
            raw = raw_from_outputs(predict_fn(x), paths)
        except KeyError as e:
            problems.append(f"{w}: {e}")
            print(f"  PROBLEM: {e}")
            continue
        for f in FINDINGS:
            used = available_raw(f, paths)
            nan = [n for n in used if np.isnan(raw[raw_column(n)].to_numpy()).any()]
            line = f"  {f:<26} uses {' + '.join(used)}"
            if len(used) < len(SPEC[f]["raw"]):
                line += f"   (this model has no {', '.join(n for n in SPEC[f]['raw'] if n not in used)})"
            if nan:
                problems.append(f"{w}: {f}: output {nan} is empty (NaN)")
                line += "   <-- EMPTY (NaN)"
            print(line)
        scores = scores_from_raw(raw)
        if not np.isfinite(scores.to_numpy()).all() and not any(pr.startswith(w + ":") for pr in problems):
            problems.append(f"{w}: some finding scores are not numbers")
    print("\nPREFLIGHT:", "ALL OK" if not problems else "PROBLEMS: " + "; ".join(problems))
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
