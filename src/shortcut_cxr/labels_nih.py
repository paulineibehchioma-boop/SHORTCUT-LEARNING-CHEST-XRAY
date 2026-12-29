"""NIH ChestX-ray14 master label table (Chapter Three, Sections 3.5.3 and 3.5.4).

Rules (agreed with the researcher):
  * pneumonia_consolidation = NIH Pneumonia OR NIH Consolidation
  * cardiomegaly            = NIH Cardiomegaly
  * pleural_effusion        = NIH Effusion
  * no_finding              = none of the three targets present (NOT NIH's own tag)
  * nih_strict_normal       = NIH's own "No Finding" tag (extra reporting only)
  * adults only: age 18 to 100
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from .findings import FINDINGS, SPEC, TARGETS  # noqa: E402

COLUMN_NAMES = {
    "Image Index": "image_id",
    "Finding Labels": "nih_labels",
    "Follow-up #": "followup",
    "Patient ID": "patient_id",
    "Patient Age": "age",
    "Patient Gender": "sex",
    "View Position": "view",
    "OriginalImage[Width": "width",
    "Height]": "height",
    "OriginalImagePixelSpacing[x": "pixel_x",
    "y]": "pixel_y",
}


def read_nih_labels(data_dir) -> pd.DataFrame:
    """Read Data_Entry_2017.csv and give the columns clean names."""
    df = pd.read_csv(Path(data_dir) / "Data_Entry_2017.csv")
    df = df.rename(columns=COLUMN_NAMES)
    return df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])


def add_splits(df: pd.DataFrame, data_dir) -> pd.DataFrame:
    """Add NIH's official split: 'train_val' or 'test' (Section 3.5.1)."""
    data_dir = Path(data_dir)
    train_val = set((data_dir / "train_val_list.txt").read_text().split())
    test = set((data_dir / "test_list.txt").read_text().split())
    out = df.copy()
    out["split"] = out["image_id"].map(
        lambda x: "test" if x in test else ("train_val" if x in train_val else "none"))
    return out


def derive_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Add the four target columns (0/1) and NIH's strict-normal flag."""
    dummies = df["nih_labels"].str.get_dummies(sep="|")

    def col(name: str) -> pd.Series:
        return dummies[name] if name in dummies else pd.Series(0, index=df.index)

    out = df.copy()
    for f in FINDINGS:      # present when ANY of the finding's NIH labels is present (findings.py)
        out[f] = (sum(col(n) for n in SPEC[f]["nih"]) > 0).astype(int)
    out["no_finding"] = (out[FINDINGS].sum(axis=1) == 0).astype(int)
    out["nih_strict_normal"] = col("No Finding").astype(int)
    return out


def filter_adults(df: pd.DataFrame, min_age: int = 18, max_age: int = 100) -> pd.DataFrame:
    """Keep adults aged min_age..max_age (drops children and impossible ages)."""
    return df[df["age"].between(min_age, max_age)].copy()


def attach_image_paths(df: pd.DataFrame, data_dir) -> pd.DataFrame:
    """Find each image file inside images_001/images, images_002/images, ..."""
    paths = {}
    for folder in sorted(Path(data_dir).glob("images_*")):
        img_dir = folder / "images"
        if img_dir.is_dir():
            with os.scandir(img_dir) as entries:
                for entry in entries:
                    if entry.name.lower().endswith(".png"):
                        paths[entry.name] = entry.path
    out = df.copy()
    out["image_path"] = out["image_id"].map(paths)
    return out


def validate_table(df: pd.DataFrame, min_age: int = 18, max_age: int = 100) -> list:
    """Return a list of problems found in the table (an empty list means it is clean)."""
    problems = []
    if df["image_id"].duplicated().any():
        problems.append(f"duplicate image ids: {int(df['image_id'].duplicated().sum())}")
    for t in TARGETS + ["nih_strict_normal"]:
        if not set(df[t].unique()) <= {0, 1}:
            problems.append(f"column {t} is not 0/1")
    expected_nf = (df[FINDINGS].sum(axis=1) == 0).astype(int)
    if (df["no_finding"] != expected_nf).any():
        problems.append("no_finding is inconsistent with the findings")
    if ((df["nih_strict_normal"] == 1) & (df["no_finding"] == 0)).any():
        problems.append("a strict-normal image is not in no_finding")
    if ((df["nih_strict_normal"] == 1) & (df[FINDINGS].sum(axis=1) > 0)).any():
        problems.append("a strict-normal image has a target finding")
    if not set(df["split"].unique()) <= {"train_val", "test"}:
        problems.append(f"unexpected split values: {sorted(df['split'].unique())}")
    shared = set(df.loc[df.split == "train_val", "patient_id"]) & set(df.loc[df.split == "test", "patient_id"])
    if shared:
        problems.append(f"patients in both train_val and test: {len(shared)}")
    if not df["age"].between(min_age, max_age).all():
        problems.append("ages outside the allowed range")
    if not set(df["view"].unique()) <= {"PA", "AP"}:
        problems.append(f"unexpected view values: {sorted(df['view'].unique())}")
    if "image_path" in df and df["image_path"].isna().any():
        problems.append(f"images with no file found: {int(df['image_path'].isna().sum())}")
    return problems
