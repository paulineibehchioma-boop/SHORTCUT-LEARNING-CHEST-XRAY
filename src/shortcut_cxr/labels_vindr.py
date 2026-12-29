"""VinDr-CXR image-level labels -> the project's targets (same definitions as the NIH table, Section 3.5.3).

  pneumonia_consolidation = Pneumonia OR Consolidation
  cardiomegaly            = Cardiomegaly
  pleural_effusion        = Pleural effusion
  no_finding              = none of the three targets (the derived category used for NIH too)
  strict_normal           = VinDr's own "No finding" tag (reported separately, as for NIH)

Several radiologists label each training image: a finding counts as present when MORE THAN HALF of the radiologists
who labelled that image marked it (with 3 radiologists: at least 2). Test images carry a single consensus label.
Column names are matched ignoring case, spaces and punctuation, so 'Pleural effusion' and 'pleural_effusion' both work.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .findings import FINDINGS, SPEC, TARGETS  # noqa: E402

# PhysioNet-format VinDr-CXR also has a Pneumonia class, which counts toward pneumonia/consolidation here.
# (The Kaggle competition version has no Pneumonia class; that path does not use this module.)
CLASSES = {f: list(SPEC[f]["vindr"]) + (["Pneumonia"] if f == "pneumonia_consolidation" else []) for f in FINDINGS}
NEEDED = {re.sub(r"[^a-z0-9]", "", c.lower()): c for c in
          sorted({c for v in CLASSES.values() for c in v} | {"No finding"})}


def norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename the columns we need to canonical names and keep image_id / rad_id."""
    mapping, lookup = {}, {norm(c): c for c in df.columns}
    for key, canon in NEEDED.items():
        if key not in lookup:
            raise KeyError(f"label column '{canon}' not found; the file has: {list(df.columns)}")
        mapping[lookup[key]] = canon
    for key, canon in (("imageid", "image_id"), ("radid", "rad_id")):
        if key in lookup:
            mapping[lookup[key]] = canon
    if "image_id" not in mapping.values():
        raise KeyError(f"no image id column in: {list(df.columns)}")
    return df.rename(columns=mapping)


def aggregate_radiologists(df: pd.DataFrame) -> pd.DataFrame:
    """One row per image: strict majority of the radiologists who labelled it."""
    labels = list(NEEDED.values())
    d = df.copy()
    d[labels] = d[labels].apply(pd.to_numeric, errors="coerce").fillna(0).clip(0, 1)
    g = d.groupby("image_id", sort=False)
    out = (g[labels].mean() > 0.5).astype(int)
    out["n_annotators"] = g["rad_id"].nunique() if "rad_id" in d else g.size()
    return out.reset_index()


def derive_targets(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for f in FINDINGS:
        out[f] = (sum((out[c] == 1).astype(int) for c in CLASSES[f]) > 0).astype(int)
    out["no_finding"] = (out[FINDINGS].sum(axis=1) == 0).astype(int)
    out["strict_normal"] = (out["No finding"] == 1).astype(int)
    out["nih_strict_normal"] = out["strict_normal"]      # same column name as the NIH table so later steps read it unchanged
    return out


def validate(df: pd.DataFrame) -> list:
    problems = []
    if df["image_id"].duplicated().any():
        problems.append("duplicate image ids after aggregation")
    for t in TARGETS + ["strict_normal"]:
        if not set(df[t].unique()) <= {0, 1}:
            problems.append(f"{t} is not 0/1")
    if ((df["strict_normal"] == 1) & (df[FINDINGS].sum(axis=1) > 0)).any():
        problems.append("images tagged 'No finding' that also carry a target finding")
    return problems
