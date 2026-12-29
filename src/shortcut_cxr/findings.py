"""The single list of study findings (Chapter Three, Sections 3.5.3 and 3.8.1).

Everything else (labels, model scores, regions, masking, statistics, report) reads this list, so the
number of findings is decided in ONE place.

SHORTCUT_FINDINGS=six   (default) the three original findings plus atelectasis, pneumothorax, nodule/mass
SHORTCUT_FINDINGS=three the original three only (kept so earlier results can be reproduced)

For every finding:
  raw      outputs of the frozen TorchXRayVision models; the finding score is the HIGHER of them
  optional the raw outputs a model is allowed not to have. The CheXpert and MIMIC-CXR models have no Nodule or Mass
           output (only PadChest has), so for nodule/mass they use their "Lung Lesion" output, the nearest class;
           a model that has none of the raw outputs stops the run with a clear message
  nih      NIH ChestX-ray14 label names; the finding is present when ANY of them is present
  vindr    VinDr-CXR class names (Kaggle VinBigData version); present when ANY is marked by the majority
  region   target region masked for this finding;  cross  region that should not matter
  note     'limited' = few VinDr-CXR positives, interpreted with extra caution
"""
import os

_ALL = {
    "pneumonia_consolidation": dict(pretty="Pneumonia/consolidation", raw=["Pneumonia", "Consolidation"],
                                    nih=["Pneumonia", "Consolidation"], vindr=["Consolidation"],
                                    region="lung", cross="cardiac", note=""),
    "cardiomegaly": dict(pretty="Cardiomegaly", raw=["Cardiomegaly"], nih=["Cardiomegaly"],
                         vindr=["Cardiomegaly"], region="cardiac", cross="lung", note=""),
    "pleural_effusion": dict(pretty="Pleural effusion", raw=["Effusion"], nih=["Effusion"],
                             vindr=["Pleural effusion"], region="pleural", cross="cardiac", note=""),
    "atelectasis": dict(pretty="Atelectasis", raw=["Atelectasis"], nih=["Atelectasis"],
                        vindr=["Atelectasis"], region="lung", cross="cardiac", note="limited"),
    "pneumothorax": dict(pretty="Pneumothorax", raw=["Pneumothorax"], nih=["Pneumothorax"],
                         vindr=["Pneumothorax"], region="pleural", cross="cardiac", note="limited"),
    "nodule_mass": dict(pretty="Nodule/mass", raw=["Nodule", "Mass", "Lung Lesion"], nih=["Nodule", "Mass"],
                        optional=["Nodule", "Mass", "Lung Lesion"],
                        vindr=["Nodule/Mass"], region="lung", cross="cardiac", note=""),
}
_THREE = ["pneumonia_consolidation", "cardiomegaly", "pleural_effusion"]
MODE = os.environ.get("SHORTCUT_FINDINGS", "six").strip().lower()
FINDINGS = _THREE if MODE == "three" else list(_ALL)
SPEC = {f: _ALL[f] for f in FINDINGS}
TARGETS = FINDINGS + ["no_finding"]
PRETTY = {f: SPEC[f]["pretty"] for f in FINDINGS}
PRETTY["no_finding"] = "No Finding (derived)"
TARGET_REGION = {f: SPEC[f]["region"] for f in FINDINGS}
CROSS_REGION = {f: SPEC[f]["cross"] for f in FINDINGS}
LIMITED = [f for f in FINDINGS if SPEC[f]["note"] == "limited"]
NF_WORD = "three" if MODE == "three" else "six"


def raw_outputs() -> list:
    """Every model output name needed, in a stable order, without repeats."""
    seen = []
    for f in FINDINGS:
        for name in SPEC[f]["raw"]:
            if name not in seen:
                seen.append(name)
    return seen


def available_raw(finding: str, pathologies) -> list:
    """The raw outputs of `finding` that this model has. Only outputs listed as optional may be missing."""
    have = set(pathologies)
    names = [n for n in SPEC[finding]["raw"] if n in have]
    missing = [n for n in SPEC[finding]["raw"] if n not in have and n not in SPEC[finding].get("optional", [])]
    if missing or not names:
        raise KeyError(f"model has no output named {missing or SPEC[finding]['raw']} (needed for {finding})")
    return names


def raw_column(name: str) -> str:
    return "p_" + name.lower()


def grid(n: int = None, max_cols: int = 3):
    """(rows, cols) for a figure with one panel per finding."""
    n = n or len(FINDINGS)
    cols = min(n, max_cols)
    return (n + cols - 1) // cols, cols


def load_fixed_thresholds(path):
    """Read the NIH fixed thresholds and check that every finding in use is covered.

    The thresholds come from the NIH run record (Step 3). A file made for a different list of findings
    stops here with a plain message instead of a KeyError in the middle of a run.
    """
    import json
    from pathlib import Path
    ref = json.loads(Path(path).read_text())
    missing = {m: [f for f in FINDINGS if f not in t] for m, t in ref["thresholds"].items()}
    missing = {m: v for m, v in missing.items() if v}
    if missing:
        raise SystemExit(
            f"The thresholds file {path} has no threshold for {sorted({f for v in missing.values() for f in v})}.\n"
            "Re-run the NIH Steps 1-3 with this findings list, then copy the thresholds from the new run record "
            "(run_record.json) into configs/nih_fixed_thresholds.json.")
    return ref


def default_thresholds_path(root):
    """configs/nih_fixed_thresholds.json, unless SHORTCUT_THRESHOLDS points somewhere else."""
    import os
    from pathlib import Path
    return os.environ.get("SHORTCUT_THRESHOLDS") or str(Path(root) / "configs" / "nih_fixed_thresholds.json")
