"""Environment detection, seeding, and run manifests (Section 3.11)."""
from __future__ import annotations

import json
import os
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

TRACKED_PACKAGES = [
    "numpy", "pandas", "scipy", "scikit-learn", "PyYAML", "matplotlib",
    "Pillow", "torch", "torchvision", "torchxrayvision", "pydicom",
]


def detect_environment() -> str:
    """Return "kaggle" when running in a Kaggle notebook, otherwise "local"."""
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or Path("/kaggle/working").exists():
        return "kaggle"
    return "local"


def set_seed(seed: int, deterministic: bool = True) -> dict:
    """Seed Python, NumPy and (if installed) PyTorch. Returns what was applied."""
    applied = {"seed": seed, "deterministic": deterministic}
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
        applied["numpy"] = True
    except ImportError:
        applied["numpy"] = False
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        applied["torch"] = True
    except ImportError:
        applied["torch"] = False
    return applied


def collect_versions(packages=None) -> dict:
    versions = {}
    for name in packages or TRACKED_PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def gpu_info() -> dict:
    try:
        import torch
    except ImportError:
        return {"torch_available": False, "cuda_available": False}
    info = {"torch_available": True, "cuda_available": torch.cuda.is_available()}
    if info["cuda_available"]:
        info["device_count"] = torch.cuda.device_count()
        info["devices"] = [
            {"name": torch.cuda.get_device_name(i),
             "memory_gb": round(torch.cuda.get_device_properties(i).total_memory / 1e9, 1)}
            for i in range(torch.cuda.device_count())
        ]
    return info


def git_commit(project_root: Path):
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=project_root,
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def build_manifest(cfg: dict, seed_info: dict, project_root: Path) -> dict:
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": cfg["environment"],
        "dataset": cfg.get("dataset", {}).get("name"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "seed": seed_info,
        "packages": collect_versions(),
        "gpu": gpu_info(),
        "git_commit": git_commit(project_root),
        "targets": cfg["targets"],
    }


def write_manifest(manifest: dict, out_dir: Path, name: str = "run_manifest.json") -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path
