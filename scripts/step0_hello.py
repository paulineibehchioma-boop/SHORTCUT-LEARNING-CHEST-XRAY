"""Step 0 check: environment, seeding, versions, and the data-protection guard."""
import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shortcut_cxr.config import EnvironmentNotAllowed, load_config  # noqa: E402
from shortcut_cxr.env import build_manifest, set_seed, write_manifest  # noqa: E402


def reproducibility_check(seed: int, deterministic: bool) -> bool:
    """Draw random numbers twice from the same seed; they must match."""
    draws = []
    for _ in range(2):
        set_seed(seed, deterministic)
        draw = [random.random() for _ in range(3)]
        try:
            import numpy as np
            draw += np.random.rand(3).tolist()
        except ImportError:
            pass
        draws.append(draw)
    return draws[0] == draws[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    try:
        cfg = load_config(ROOT, dataset=args.dataset)
    except EnvironmentNotAllowed as err:
        print(f"REFUSED: {err}")
        return 2

    seed = args.seed if args.seed is not None else cfg["seed"]
    seed_info = set_seed(seed, cfg["deterministic"])
    manifest = build_manifest(cfg, seed_info, ROOT)
    out_path = write_manifest(manifest, Path(cfg["paths"]["work_dir"]) / "runs")

    print("=== Step 0: environment check ===")
    print(f"Environment : {cfg['environment']}")
    print(f"Dataset     : {manifest['dataset'] or '(none selected)'}")
    print(f"Data root   : {cfg['paths']['data_root']}")
    print(f"Work dir    : {cfg['paths']['work_dir']}")
    print(f"Python      : {manifest['python']}")
    print(f"GPU         : {manifest['gpu']}")
    print(f"Seed        : {seed} (deterministic={cfg['deterministic']})")
    print("Packages:")
    for name, version in manifest["packages"].items():
        print(f"  {name:<18} {version}")
    ok = reproducibility_check(seed, cfg["deterministic"])
    print(f"Reproducibility check (same seed, same numbers): {'PASS' if ok else 'FAIL'}")
    print(f"Manifest written to: {out_path}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
