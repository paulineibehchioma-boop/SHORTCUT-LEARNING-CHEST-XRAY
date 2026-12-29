"""Configuration loading, path resolution, and the data-protection guard."""
from __future__ import annotations

from pathlib import Path

import yaml

from .env import detect_environment


class EnvironmentNotAllowed(RuntimeError):
    """Raised when a dataset is not allowed in the current environment."""


def _read_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def assert_environment_allowed(cfg: dict) -> None:
    """Refuse to run restricted data (Nigerian images) on Kaggle (Section 3.12)."""
    dataset = cfg.get("dataset")
    if not dataset:
        return
    if cfg["environment"] == "kaggle" and not dataset.get("allow_on_kaggle", True):
        raise EnvironmentNotAllowed(
            f"Dataset '{dataset['name']}' must not be used on Kaggle "
            "(see Section 3.12: patient images stay on a controlled local or "
            "hospital machine). Run this step locally instead."
        )


def load_config(project_root: Path, dataset: str | None = None,
                environment: str | None = None) -> dict:
    """Load base config, optional dataset config, and resolve environment paths."""
    project_root = Path(project_root)
    cfg = _read_yaml(project_root / "configs" / "base.yaml")
    cfg["environment"] = environment or detect_environment()
    if dataset:
        cfg["dataset"] = _read_yaml(project_root / "configs" / "datasets" / f"{dataset}.yaml")

    raw_paths = cfg["paths"][cfg["environment"]]
    resolved = {}
    for key, value in raw_paths.items():
        p = Path(value).expanduser()
        resolved[key] = p if p.is_absolute() else (project_root / p)
    cfg["paths"] = {k: str(v) for k, v in resolved.items()}

    assert_environment_allowed(cfg)
    return cfg
