"""Frozen TorchXRayVision models and the mapping to the four study targets.

Chapter Three, Sections 3.5.3, 3.6 and 3.7. Models are used exactly as released:
no retraining, no fine-tuning.

Image pipeline (the same for baseline and masked images, by construction):
    raw 8-bit image -> normalise to [-1024, 1024] -> centre crop -> resize to
    224 x 224 -> [optional mask on this 224 x 224 grid, filled with `fill`] -> model.

Target scores (agreed rules; the list lives in findings.py):
    pneumonia_consolidation = max(Pneumonia, Consolidation)     cardiomegaly = Cardiomegaly
    pleural_effusion        = Effusion                          atelectasis  = Atelectasis
    pneumothorax            = Pneumothorax                      nodule_mass  = max(Nodule, Mass) (PadChest model);
                                                                             Lung Lesion for the CheXpert / MIMIC-CXR models,
                                                                             which have no Nodule or Mass output
    no_finding              = 1 - max(all finding scores)   INTERNAL HELPER ONLY: it is NOT a probability
                              of No Finding and is never used for AUROC or calibration (Sections 3.5.3, 3.8.8).
                              The reported No Finding result is the thresholded binary call from the three targets.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image

from .findings import FINDINGS, SPEC, TARGETS, raw_column, raw_outputs  # noqa: E402

RAW_NAMES = {raw_column(n): n for n in raw_outputs()}     # e.g. p_effusion -> "Effusion"
RAW_COLUMNS = list(RAW_NAMES)
SCORE_COLUMNS = list(TARGETS)
INPUT_SIZE = 224


# ---------------------------------------------------------------- outputs -> targets
def raw_from_outputs(outputs: np.ndarray, pathologies: list) -> pd.DataFrame:
    """Pick the four outputs we need out of the model's 18, by name."""
    from .findings import available_raw
    outputs = np.asarray(outputs)
    for f in FINDINGS:
        available_raw(f, pathologies)            # stops with a clear message when a needed output is missing
    cols = {}
    for column, name in RAW_NAMES.items():
        # an output this model does not have (only allowed for the optional ones) is left empty (NaN)
        cols[column] = outputs[:, list(pathologies).index(name)] if name in pathologies else np.full(len(outputs), np.nan)
    return pd.DataFrame(cols)


def scores_from_raw(raw: pd.DataFrame) -> pd.DataFrame:
    """Apply the agreed rules: each finding score is the higher of its raw outputs (findings.py)."""
    out = pd.DataFrame(index=raw.index)
    for f in FINDINGS:
        cols = [raw_column(n) for n in SPEC[f]["raw"]]
        out[f] = raw[cols].max(axis=1, skipna=True)     # an empty (missing) output is ignored
    out["no_finding"] = 1.0 - out[FINDINGS].max(axis=1)
    return out


# ---------------------------------------------------------------- image preparation
def load_raw_image(path) -> np.ndarray:
    """Load an 8-bit image as a 2-D float32 array with values 0..255."""
    with Image.open(path) as im:
        arr = np.array(im.convert("L"), dtype=np.float32)
    return arr


def apply_mask(img: np.ndarray, mask: np.ndarray, fill: float = 0.0) -> np.ndarray:
    """Return a copy of img with the masked pixels set to `fill` (same scale as img)."""
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != img.shape:
        raise ValueError(f"mask shape {mask.shape} does not match image shape {img.shape}")
    out = img.copy()
    out[mask] = fill
    return out


def normalize(img: np.ndarray, maxval: float = 255.0) -> np.ndarray:
    """Map 0..maxval to -1024..1024 (the range TorchXRayVision models expect)."""
    if img.max() > maxval:
        raise ValueError(f"image max {img.max()} is above the expected bound {maxval}")
    return (2.0 * (img.astype(np.float32) / maxval) - 1.0) * 1024.0


def default_transform():
    """Centre crop then resize to 224 x 224, using the library's own transforms."""
    import torchvision
    import torchxrayvision as xrv
    return torchvision.transforms.Compose(
        [xrv.datasets.XRayCenterCrop(), xrv.datasets.XRayResizer(INPUT_SIZE)])


def prepare_image(raw: np.ndarray, mask=None, fill: float = 0.0, transform=None) -> np.ndarray:
    """Raw image (+ optional mask on the model grid) -> model input of shape (1, 224, 224).

    `fill` is on the raw 0..255 scale (0 = black). The mask is applied AFTER the crop
    and resize, so its edges stay crisp and it covers exactly what the model sees.
    """
    img = normalize(raw)[None, ...]
    transform = transform if transform is not None else default_transform()
    img = np.asarray(transform(img), dtype=np.float32)
    if mask is not None:
        fill_value = (2.0 * fill / 255.0 - 1.0) * 1024.0
        img[0] = apply_mask(img[0], mask, fill_value)
    return img


# ---------------------------------------------------------------- running a model
def make_torch_predict_fn(weights: str, device: str = "cuda"):
    """Load one frozen model. Returns (predict_fn, pathologies)."""
    import torch
    import torchxrayvision as xrv
    model = xrv.models.DenseNet(weights=f"densenet121-res224-{weights}").to(device).eval()
    # Use the model's own probabilities: switch off the library's operating-point rescaling
    # (it only shifts scores around a per-label threshold) and apply the sigmoid ourselves.
    model.op_threshs = None

    def predict_fn(batch: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            out = torch.sigmoid(model(torch.from_numpy(batch).to(device)))
        return out.cpu().numpy()

    return predict_fn, list(model.pathologies)


def predict_table(df: pd.DataFrame, predict_fn, pathologies: list, transform=None,
                  batch_size: int = 32, workers: int = 4, mask_fn=None, fill: float = 0.0):
    """Score every row of df (needs image_id and image_path). Returns (table, seconds).

    mask_fn(image_id) -> boolean mask on the 224 x 224 model grid, or None.
    Not used in Step 2; later steps pass the masking conditions through it.
    """
    ids = df["image_id"].tolist()
    paths = df["image_path"].tolist()

    def prep(pair):
        image_id, path = pair
        raw = load_raw_image(path)
        mask = mask_fn(image_id) if mask_fn is not None else None
        return prepare_image(raw, mask=mask, fill=fill, transform=transform)

    start = time.time()
    chunks = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i in range(0, len(ids), batch_size):
            batch = np.stack(list(pool.map(prep, zip(ids[i:i + batch_size], paths[i:i + batch_size]))))
            chunks.append(np.asarray(predict_fn(batch)))
    outputs = np.vstack(chunks) if chunks else np.zeros((0, len(pathologies)))
    raw_df = raw_from_outputs(outputs, pathologies)
    result = pd.concat([pd.DataFrame({"image_id": ids}), raw_df, scores_from_raw(raw_df)], axis=1)
    return result, time.time() - start
