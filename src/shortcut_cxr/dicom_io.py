"""DICOM to 8-bit image conversion, identical for every dataset (VinDr-CXR now, the Nigerian images in Step 10).

Design choice that matters for the domain-shift analysis: the vendor's window preset (WindowCenter/WindowWidth) is
NOT used by default. Presets differ between scanners and would put site-specific processing into the comparison, so
every image is scaled the same way: clip to the 0.1th and 99.9th percentile, then map linearly to 0..255.
MONOCHROME1 images (white = air) are inverted so that every image has the usual orientation of intensities.
NIH images are already 8-bit PNG, so the conversion differs in kind from NIH; the report must say so.
"""
from __future__ import annotations

import numpy as np

LOW_PCT, HIGH_PCT = 0.1, 99.9


def to_uint8(pixels, photometric: str = "MONOCHROME2", slope: float = 1.0, intercept: float = 0.0,
             window=None) -> np.ndarray:
    """2-D pixel array -> uint8 (0..255). `window` = (centre, width) to use the vendor preset instead (off by default)."""
    a = np.asarray(pixels, dtype=np.float64) * float(slope) + float(intercept)
    if a.ndim != 2:
        raise ValueError(f"expected a 2-D image, got shape {a.shape}")
    if window is not None and window[1] > 0:
        lo, hi = window[0] - window[1] / 2.0, window[0] + window[1] / 2.0
    else:
        lo, hi = np.percentile(a, [LOW_PCT, HIGH_PCT])
    if hi <= lo:                                   # flat image: nothing to scale
        out = np.zeros(a.shape, dtype=np.uint8)
    else:
        out = np.rint(255.0 * (np.clip(a, lo, hi) - lo) / (hi - lo)).astype(np.uint8)
    if str(photometric).upper().strip() == "MONOCHROME1":
        out = 255 - out
    return out


def squash_square(img: np.ndarray, size: int = 1024) -> np.ndarray:
    """Resize to size x size WITHOUT keeping the aspect ratio (the CheXmask masks use the same convention)."""
    from PIL import Image
    return np.asarray(Image.fromarray(img).resize((size, size), Image.Resampling.LANCZOS))


def read_dicom_uint8(path, size: int = 1024, use_window: bool = False) -> np.ndarray:
    """Read one DICOM file and return a size x size uint8 array (needs `pip install pydicom`)."""
    try:
        import pydicom
    except ImportError as e:                       # pragma: no cover
        raise ImportError("pydicom is needed to read DICOM files: pip install pydicom") from e
    ds = pydicom.dcmread(str(path))
    arr = ds.pixel_array
    if arr.ndim == 3 and arr.shape[-1] in (3, 4):  # RGB-stored greyscale: take one channel
        arr = arr[..., 0]
    window = None
    if use_window and hasattr(ds, "WindowCenter") and hasattr(ds, "WindowWidth"):
        c, w = ds.WindowCenter, ds.WindowWidth
        window = (float(c[0] if hasattr(c, "__len__") else c), float(w[0] if hasattr(w, "__len__") else w))
    img = to_uint8(arr, getattr(ds, "PhotometricInterpretation", "MONOCHROME2"),
                   float(getattr(ds, "RescaleSlope", 1.0)), float(getattr(ds, "RescaleIntercept", 0.0)), window)
    return squash_square(img, size)
