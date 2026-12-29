"""Write configs/nih_fixed_thresholds.json from the finished NIH run (Step 9b run record).

    python scripts/make_nih_thresholds.py --run-record <work>/report/run_record.json

The VinDr-CXR step applies the NIH validation thresholds unchanged. They are read from the run record of the NIH run
with the same list of findings, so the two datasets are always compared with the same thresholds and weights.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shortcut_cxr.findings import FINDINGS  # noqa: E402


def build(record: dict) -> dict:
    thr = record["thresholds_fixed_on_nih_validation"]
    if not isinstance(thr, dict):
        raise SystemExit(f"The run record has no usable thresholds: {thr}")
    for m, t in thr.items():
        gone = [f for f in FINDINGS if f not in t]
        if gone:
            raise SystemExit(f"The run record has no threshold for {gone} (model {m}). "
                             "Run the NIH steps with the same list of findings first.")
    weights = {}
    for m, v in record["weights"].items():
        if not isinstance(v, list) or not v:
            raise SystemExit(f"The run record has no weight file for {m}: {v}")
        weights[m] = v[0]
    return {"source": "run_record.json of the NIH run (Youden thresholds fixed on the NIH validation set, all views)",
            "findings": list(FINDINGS),
            "thresholds": {m: {f: float(t[f]) for f in FINDINGS} for m, t in thr.items()},
            "weights": weights, "seed": record.get("seed"), "nih_packages": record.get("packages")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-record", required=True)
    ap.add_argument("--out", default=str(ROOT / "configs" / "nih_fixed_thresholds.json"))
    args = ap.parse_args(argv)
    out = build(json.loads(Path(args.run_record).read_text()))
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"Wrote {args.out}")
    for m, t in out["thresholds"].items():
        print(f"  {m}: " + ", ".join(f"{f} {v:.3f}" for f, v in t.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
