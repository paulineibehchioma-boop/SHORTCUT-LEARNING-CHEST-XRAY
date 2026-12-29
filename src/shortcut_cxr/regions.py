"""Anatomical regions built from CheXmask lung and heart masks (Chapter Three, Section 3.8.1).

Regions (all boolean arrays with the image's shape):
    lung            left lung OR right lung
    cardiac         the heart mask (cardiac silhouette)
    pleural         lung plus an outer band of `margin_frac` of the image width
                    (pleural spaces, costophrenic angles); the band excludes the gap
                    between the lungs (mediastinum) and the heart
    thoracic        convex hull of (pleural OR heart), grown by `thoracic_frac` of the width
    non_anatomical  everything outside the thoracic region (borders, corners, text, markers)

Each finding has a target region and a cross-region (a region that should NOT matter):
    pneumonia_consolidation -> lung     | cross: cardiac
    cardiomegaly            -> cardiac  | cross: lung
    pleural_effusion        -> pleural  | cross: cardiac
    atelectasis, nodule_mass-> lung     | cross: cardiac;  pneumothorax -> pleural | cross: cardiac
    (single source: findings.py)
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull

REGION_NAMES = ["lung", "cardiac", "pleural", "thoracic", "non_anatomical"]
from .findings import CROSS_REGION, TARGET_REGION  # noqa: E402,F401  (defined once, in findings.py)


def decode_rle(rle: str, height: int = 1024, width: int = 1024) -> np.ndarray:
    """Decode a CheXmask run-length string ("start length start length ...", 1-based
    starts, row-major order) into a boolean mask of shape (height, width)."""
    runs = np.array(str(rle).split(), dtype=np.int64)
    if runs.size % 2:
        raise ValueError("RLE must contain an even number of values")
    starts = runs[0::2] - 1
    ends = starts + runs[1::2]
    n = height * width
    if starts.size and (starts.min() < 0 or ends.max() > n):
        raise ValueError("RLE run falls outside the image")
    flat = np.zeros(n + 1, dtype=np.int64)
    flat[starts] += 1
    flat[ends] -= 1
    return (np.cumsum(flat[:-1]) > 0).reshape(height, width)


def to_model_grid(mask: np.ndarray, size: int = 224) -> np.ndarray:
    """Centre-crop a mask to a square and shrink it to size x size (the model's input grid)."""
    mask = np.asarray(mask, dtype=bool)
    height, width = mask.shape
    side = min(height, width)
    top, left = height // 2 - side // 2, width // 2 - side // 2
    square = mask[top:top + side, left:left + side]
    small = Image.fromarray(square.astype(np.uint8) * 255).resize((size, size), Image.BOX)
    return np.asarray(small) >= 128


def grow(mask: np.ndarray, radius_px: int) -> np.ndarray:
    """Grow a mask outward by radius_px pixels (the original mask is included)."""
    if radius_px <= 0 or not mask.any():
        return mask.copy()
    return ndi.distance_transform_edt(~mask) <= radius_px


def convex_hull_mask(mask: np.ndarray) -> np.ndarray:
    """Filled convex hull of a mask (returns the mask itself if a hull is impossible)."""
    height, width = mask.shape
    edge = mask & ~ndi.binary_erosion(mask)
    ys, xs = np.nonzero(edge)
    if len(xs) < 3:
        return mask.copy()
    pts = np.column_stack([xs, ys])
    try:
        hull = ConvexHull(pts)
    except Exception:  # noqa: BLE001  (degenerate, e.g. all points on one line)
        return mask.copy()
    polygon = [tuple(int(v) for v in p) for p in pts[hull.vertices]]
    canvas = Image.new("L", (width, height), 0)
    ImageDraw.Draw(canvas).polygon(polygon, outline=1, fill=1)
    return np.array(canvas, dtype=bool)


def build_regions(left: np.ndarray, right: np.ndarray, heart: np.ndarray,
                  margin_frac: float = 0.03, thoracic_frac: float = 0.02) -> dict:
    """Build the five study regions from the three CheXmask masks."""
    left, right, heart = (np.asarray(x, dtype=bool) for x in (left, right, heart))
    lung = left | right
    width = lung.shape[1]
    band = grow(lung, int(round(margin_frac * width)))
    # Keep only the outer band: not the gap between the lungs (mediastinum), not the heart.
    pleural = lung | (band & ~convex_hull_mask(lung) & ~heart)
    hull = convex_hull_mask(pleural | heart)
    thoracic = grow(hull, int(round(thoracic_frac * width))) | pleural | heart
    return {"lung": lung, "cardiac": heart, "pleural": pleural,
            "thoracic": thoracic, "non_anatomical": ~thoracic}


def region_fractions(regions: dict) -> dict:
    """Share of the image covered by each region."""
    return {name: float(mask.mean()) for name, mask in regions.items()}


def check_nesting(regions: dict) -> list:
    """Problems with how the regions fit together (empty list = consistent)."""
    problems = []
    if (regions["lung"] & ~regions["pleural"]).any():
        problems.append("lung is not inside pleural")
    if (regions["pleural"] & ~regions["thoracic"]).any():
        problems.append("pleural is not inside thoracic")
    if (regions["cardiac"] & ~regions["thoracic"]).any():
        problems.append("cardiac is not inside thoracic")
    if (regions["non_anatomical"] & regions["thoracic"]).any():
        problems.append("non_anatomical overlaps thoracic")
    if not (regions["non_anatomical"] | regions["thoracic"]).all():
        problems.append("regions do not cover the whole image")
    return problems
