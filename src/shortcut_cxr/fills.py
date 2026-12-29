"""Fill values for hidden pixels (Chapter Three, Section 3.8.7).

All functions work on the 224 x 224 model grid, on the -1024..1024 scale, where black = -1024.

    black      constant black (primary fill)
    mean_grey  every hidden pixel gets the mean intensity of THAT image's visible (unmasked) pixels
    blur       hidden pixels show a Gaussian-blurred copy of the unmasked image (sigma in grid pixels);
               fine detail is removed, coarse brightness layout is kept
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

BLACK = -1024.0
FILLS = ("black", "mean_grey", "blur")
DEFAULT_SIGMA = 8.0


def blur_batch(images: np.ndarray, sigma: float = DEFAULT_SIGMA) -> np.ndarray:
    """Blur each image of a (B, H, W) batch on its own (no mixing between images)."""
    return ndi.gaussian_filter(np.asarray(images, dtype=np.float32), sigma=(0, sigma, sigma), mode="reflect")


def fill_images(images: np.ndarray, masks: np.ndarray, fill: str = "black",
                blurred: np.ndarray | None = None, sigma: float = DEFAULT_SIGMA) -> np.ndarray:
    """Return a copy of `images` (B, H, W) with the pixels where `masks` is True replaced by the fill."""
    images = np.asarray(images, dtype=np.float32)
    masks = np.asarray(masks, dtype=bool)
    if images.shape != masks.shape:
        raise ValueError(f"mask shape {masks.shape} does not match images {images.shape}")
    if fill == "black":
        return np.where(masks, np.float32(BLACK), images)
    if fill == "mean_grey":
        visible = ~masks
        count = visible.sum(axis=(1, 2))
        total = (images * visible).sum(axis=(1, 2), dtype=np.float64)
        mean = np.where(count > 0, total / np.maximum(count, 1), 0.0).astype(np.float32)
        return np.where(masks, mean[:, None, None], images)
    if fill == "blur":
        if blurred is None:
            blurred = blur_batch(images, sigma)
        return np.where(masks, np.asarray(blurred, dtype=np.float32), images)
    raise ValueError(f"unknown fill '{fill}' (use one of {FILLS})")
