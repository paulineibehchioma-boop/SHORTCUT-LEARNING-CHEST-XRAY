"""Step 10 helpers: Nigerian chest radiographs (Sections 3.5.2 and 3.12).

The Nigerian images carry NO labels, so this module only supports label-free analyses. Everything that is
applied to the images after they are converted to the 224 x 224 model grid is the SAME frozen code as for NIH
(models_xrv, regions, conditions, fills, attribution). What is new here is:

  * reading DICOM / PNG / JPEG into the same 1024 x 1024 8-bit convention as VinDr-CXR (dicom_io),
  * a header audit (which identifying DICOM tags are still filled in) and pseudonymous image IDs,
  * lung and heart segmentation (the CheXmask masks used for NIH do not exist for these images),
  * quality checks of the segmentation,
  * small label-free statistics helpers.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi

from .ctr import PLAUSIBLE, cardiothoracic_ratio
from .dicom_io import read_dicom_uint8, squash_square, to_uint8
from .regions import build_regions, check_nesting, to_model_grid

GRID = 224
IMAGE_SUFFIXES = {".dcm", ".dicom", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

# DICOM tags that can identify a person (checked, never stored). Dates are quasi-identifiers.
IDENTIFYING_TAGS = ["PatientName", "PatientID", "PatientBirthDate", "PatientAddress", "OtherPatientIDs",
                    "PatientTelephoneNumbers", "InstitutionName", "InstitutionAddress", "ReferringPhysicianName",
                    "PerformingPhysicianName", "OperatorsName", "AccessionNumber", "StudyDate", "SeriesDate",
                    "AcquisitionDate", "ContentDate", "StudyID"]
# Non-identifying technical fields that are kept (useful to describe the data and to explain domain shift).
KEPT_TAGS = ["Modality", "ViewPosition", "Manufacturer", "PhotometricInterpretation", "BurnedInAnnotation"]


# ---------------------------------------------------------------- finding and reading files
def is_dicom(path) -> bool:
    """True when the file has the DICOM preamble (DICOM files often have no extension)."""
    try:
        with open(path, "rb") as fh:
            fh.seek(128)
            return fh.read(4) == b"DICM"
    except OSError:
        return False


def list_images(folder) -> list:
    """All candidate image files below `folder`, sorted (so the order, and the pseudonyms, are reproducible)."""
    folder = Path(folder)
    out = []
    for p in sorted(folder.rglob("*")):
        if p.is_file() and not p.name.startswith(".") and (p.suffix.lower() in IMAGE_SUFFIXES or
                                                            (p.suffix == "" and is_dicom(p))):
            out.append(p)
    return out


def salted_hash(value, salt: str, n: int = 12) -> str:
    return hashlib.sha256(f"{salt}|{value}".encode("utf-8")).hexdigest()[:n]


def audit_dataset_header(ds) -> dict:
    """Which identifying tags are filled in (True/False, never the values) plus the kept technical fields."""
    def filled(name):
        v = getattr(ds, name, None)
        return v is not None and str(v).strip() not in ("", "None")
    out = {f"has_{t}": bool(filled(t)) for t in IDENTIFYING_TAGS}
    for t in KEPT_TAGS:
        v = getattr(ds, t, None)
        out[t] = "" if v is None else str(v).strip()
    return out


def read_one(path, size: int = 1024, salt: str = "", dicom_reader=None, dicom_header_reader=None) -> tuple:
    """Read one file -> (uint8 size x size image, metadata dict without identifiers).

    DICOM: identical to VinDr-CXR (percentile window, MONOCHROME1 inverted, squashed to a square).
    PNG/JPEG: already 8 bit like NIH, so used as they are (greyscale, squashed to a square); 16-bit files
    are scaled like DICOM pixel data.
    """
    path = Path(path)
    meta = {"source_format": "", "orig_rows": np.nan, "orig_cols": np.nan, "patient_key": "", "view": "unknown"}
    if is_dicom(path):
        meta["source_format"] = "dicom"
        header = (dicom_header_reader or _read_header)(path)
        meta.update(audit_dataset_header(header))
        meta["orig_rows"] = int(getattr(header, "Rows", np.nan)) if getattr(header, "Rows", None) else np.nan
        meta["orig_cols"] = int(getattr(header, "Columns", np.nan)) if getattr(header, "Columns", None) else np.nan
        pid = str(getattr(header, "PatientID", "") or "").strip()
        meta["patient_key"] = salted_hash(pid, salt) if pid else ""
        vp = str(getattr(header, "ViewPosition", "") or "").strip().upper()
        meta["view"] = vp if vp in ("PA", "AP") else "unknown"
        img = (dicom_reader or read_dicom_uint8)(path, size)
        return np.asarray(img, dtype=np.uint8), meta
    with Image.open(path) as im:
        meta["source_format"] = path.suffix.lower().lstrip(".")
        meta["orig_cols"], meta["orig_rows"] = im.size
        if im.mode in ("I;16", "I;16B", "I", "F"):
            img = to_uint8(np.array(im, dtype=np.float64))
        else:
            img = np.array(im.convert("L"), dtype=np.uint8)
    return squash_square(img, size), meta


def _read_header(path):
    import pydicom
    return pydicom.dcmread(str(path), stop_before_pixels=True)


# ---------------------------------------------------------------- segmentation
def clean_mask(mask: np.ndarray, keep: int = 1, min_frac: float = 0.0) -> np.ndarray:
    """Keep the `keep` largest connected pieces, fill holes. Removes the speckle a pixel-wise network leaves."""
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return mask
    lab, n = ndi.label(mask)
    sizes = ndi.sum(mask, lab, index=np.arange(1, n + 1))
    order = np.argsort(sizes)[::-1][:keep]
    out = np.isin(lab, order + 1)
    if min_frac > 0:
        out &= np.isin(lab, [i + 1 for i in order if sizes[i] >= min_frac * mask.size])
    return ndi.binary_fill_holes(out)


def load_pspnet(device: str):
    """TorchXRayVision's ChestX-Det PSPNet (weights are downloaded once by the library). Returns a segment function.

    segment_fn(img_uint8_square) -> (left_lung, right_lung, heart) boolean arrays (512 x 512).
    """
    import torch
    import torchvision
    import torchxrayvision as xrv
    model = xrv.baseline_models.chestx_det.PSPNet().to(device).eval()
    names = list(model.targets)
    idx = [names.index(n) for n in ("Left Lung", "Right Lung", "Heart")]
    transform = torchvision.transforms.Compose([xrv.datasets.XRayCenterCrop(), xrv.datasets.XRayResizer(512)])

    def segment_fn(img: np.ndarray):
        x = xrv.datasets.normalize(np.asarray(img, dtype=np.float32), 255)[None, ...]
        x = torch.from_numpy(np.asarray(transform(x), dtype=np.float32))[None].to(device)
        with torch.no_grad():
            pred = torch.sigmoid(model(x))[0].cpu().numpy()
        return tuple(pred[i] > 0.5 for i in idx)
    return segment_fn


def read_mask_file(path, shape=None) -> np.ndarray | None:
    """A hand-made or externally produced binary mask (any size): non-zero pixels are the structure."""
    if path is None or not Path(path).exists():
        return None
    with Image.open(path) as im:
        arr = np.array(im.convert("L")) > 0
    return arr


def segment_to_grid(left, right, heart, clean: bool = True) -> tuple:
    """Three masks of any (square) size -> cleaned masks on the 224 model grid."""
    if clean:
        left, right = clean_mask(left), clean_mask(right)
        heart = clean_mask(heart)
    return tuple(to_model_grid(m, GRID) for m in (left, right, heart))


def regions_from_masks(left224, right224, heart224, margin: float = 0.03, thoracic: float = 0.02) -> dict:
    return build_regions(left224, right224, heart224, margin, thoracic)


# ---------------------------------------------------------------- quality control of the regions
QC_LIMITS = dict(ctr=PLAUSIBLE, lung_frac=(0.08, 0.60), heart_frac=(0.01, 0.25), min_lung_each=0.02,
                 balance=(0.35, 2.9))


def region_qc(left, right, heart, regions) -> dict:
    """Automatic plausibility checks of one image's masks (all on the 224 grid). True in `qc_pass` = no check failed.

    These are screening rules, not proof of a good segmentation: the overlay sheets must still be looked at.
    """
    la, ra, ha = left.mean(), right.mean(), heart.mean()
    lung = left | right
    ctr = float(cardiothoracic_ratio(heart[None], lung[None])[0]) if heart.any() and lung.any() else np.nan
    balance = la / ra if ra > 0 else np.inf
    nest = check_nesting(regions)
    fails = []
    if min(la, ra) < QC_LIMITS["min_lung_each"]:
        fails.append("a lung is missing or tiny")
    if not (QC_LIMITS["balance"][0] <= balance <= QC_LIMITS["balance"][1]):
        fails.append("left/right lung areas very unequal")
    if not (QC_LIMITS["lung_frac"][0] <= lung.mean() <= QC_LIMITS["lung_frac"][1]):
        fails.append("lung area implausible")
    if not (QC_LIMITS["heart_frac"][0] <= ha <= QC_LIMITS["heart_frac"][1]):
        fails.append("heart missing or implausible size")
    if ctr != ctr or not (QC_LIMITS["ctr"][0] <= ctr <= QC_LIMITS["ctr"][1]):
        fails.append("cardiothoracic ratio implausible")
    if nest:
        fails.append("regions not nested")
    return dict(left_frac=float(la), right_frac=float(ra), heart_frac=float(ha), lung_frac=float(lung.mean()),
                ctr=ctr, lr_balance=float(balance), qc_pass=not fails, qc_reason="; ".join(fails))


# ---------------------------------------------------------------- label-free statistics
def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def cohens_kappa(a, b) -> float:
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def cluster_boot(values, groups, stat, n_boot: int = 2000, seed: int = 42) -> tuple:
    """(estimate, lo, hi): percentile bootstrap of stat(values) resampling whole clusters (patients)."""
    values = np.asarray(values, dtype=float)
    codes, inv = np.unique(np.asarray(groups), return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(codes))]
    rng = np.random.default_rng(seed)
    est = float(stat(values))
    boots = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(codes), len(codes))
        boots[b] = stat(values[np.concatenate([members[k] for k in pick])])
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return est, float(lo), float(hi)


def spearman_ci(x, y, groups, n_boot: int = 1000, seed: int = 42) -> tuple:
    """Spearman correlation with a cluster bootstrap interval; NaN pairs are dropped."""
    from scipy.stats import spearmanr
    x, y, g = np.asarray(x, float), np.asarray(y, float), np.asarray(groups)
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y, g = x[ok], y[ok], g[ok]
    if len(x) < 5 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return (np.nan, np.nan, np.nan, int(len(x)))
    codes, inv = np.unique(g, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(codes))]
    rng = np.random.default_rng(seed)
    est = float(spearmanr(x, y)[0])
    boots = []
    for _ in range(n_boot):
        idx = np.concatenate([members[k] for k in rng.integers(0, len(codes), len(codes))])
        if np.ptp(x[idx]) and np.ptp(y[idx]):
            boots.append(spearmanr(x[idx], y[idx])[0])
    lo, hi = np.percentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan)
    return est, float(lo), float(hi), int(len(x))


def nih_flag_rate(sens: float, spec: float, prevalence: float) -> float:
    """Share of NIH test images called positive at the fixed threshold, from sensitivity, specificity, prevalence."""
    return float(sens * prevalence + (1 - spec) * (1 - prevalence))


def pseudonyms(n: int, prefix: str = "NG") -> list:
    return [f"{prefix}_{i + 1:04d}" for i in range(n)]
