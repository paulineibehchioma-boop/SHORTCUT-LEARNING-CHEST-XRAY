"""Masking conditions on the 224 x 224 model grid (Chapter Three, Sections 3.8.3 to 3.8.7).

Every condition is a boolean mask (True = hide, filled with black). Baseline = no mask.

Finding-specific conditions (target / cross regions come from regions.py):
    target_masked        hide the finding's target region
    target_only          hide everything EXCEPT the target region
    cross_masked         hide a region that should not matter for the finding
    random_area_matched  hide a random ellipse with the same area as the target region
General conditions (do not depend on the finding):
    border               frame of 10% of the width on each side (non-anatomical pixels only)
    corners              four corner squares of 20% of the width (non-anatomical pixels only)
    marker_text          very bright spots outside the thorax (markers, text) plus the corners
    nonanatomical        everything outside the thoracic region
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from .regions import CROSS_REGION, TARGET_REGION, build_regions, decode_rle, to_model_grid

GRID = 224
STORED = ["lung", "cardiac", "pleural", "thoracic"]
FINDING_CONDITIONS = ["target_masked", "target_only", "cross_masked", "random_area_matched"]
GENERAL_CONDITIONS = ["border", "corners", "marker_text", "nonanatomical"]
ALL_CONDITIONS = FINDING_CONDITIONS + GENERAL_CONDITIONS
# Controls for the general conditions: one random ellipse with the same area as the matching mask
CONTROL_CONDITIONS = [f"area_control_{c}" for c in GENERAL_CONDITIONS]
FINDINGS = list(TARGET_REGION)


# ------------------------------------------------------------------ stored regions
def pack_regions(regions: dict) -> np.ndarray:
    """(4, 224, 28) uint8: the four stored regions, bit-packed along each row."""
    return np.packbits(np.stack([regions[n] for n in STORED]), axis=-1)


def unpack_regions(packed: np.ndarray, size: int = GRID) -> dict:
    """Inverse of pack_regions; works on a single image or a batch (leading axis)."""
    bits = np.unpackbits(packed, axis=-1)[..., :size].astype(bool)
    return {name: bits[..., i, :, :] for i, name in enumerate(STORED)}


def ok_path(cache_file) -> Path:
    return Path(cache_file).with_suffix(".ok.npy")


def build_region_cache(entries, n_rows: int, cache_file, margin: float = 0.03,
                       thoracic: float = 0.02, workers: int = 4):
    """Build the region cache. `entries` has columns position, rle_left, rle_right, rle_heart, h, w."""
    arr = np.lib.format.open_memmap(str(cache_file), mode="w+", dtype=np.uint8, shape=(n_rows, 4, GRID, GRID // 8))
    ok = np.zeros(n_rows, dtype=bool)

    def work(row):
        h, w = int(row.h), int(row.w)
        left, right, heart = (to_model_grid(decode_rle(r, h, w), GRID)
                              for r in (row.rle_left, row.rle_right, row.rle_heart))
        return int(row.position), pack_regions(build_regions(left, right, heart, margin, thoracic))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for position, packed in pool.map(work, entries.itertuples(index=False)):
            arr[position] = packed
            ok[position] = True
    arr.flush()
    np.save(ok_path(cache_file), ok)
    return cache_file


# ------------------------------------------------------------------ geometric masks
def border_mask(frac: float = 0.10, size: int = GRID) -> np.ndarray:
    width = int(round(frac * size))
    m = np.zeros((size, size), dtype=bool)
    m[:width], m[-width:], m[:, :width], m[:, -width:] = True, True, True, True
    return m


def corner_mask(frac: float = 0.20, size: int = GRID) -> np.ndarray:
    c = int(round(frac * size))
    m = np.zeros((size, size), dtype=bool)
    m[:c, :c], m[:c, -c:], m[-c:, :c], m[-c:, -c:] = True, True, True, True
    return m


def random_area_matched(target: np.ndarray, rng, attempts: int = 20) -> np.ndarray:
    """Random ellipse with (nearly) the same area as `target`, placed where it overlaps it least."""
    size = target.shape[0]
    area = int(target.sum())
    if area == 0:
        return np.zeros_like(target)
    yy, xx = np.mgrid[:size, :size]
    best, best_overlap = None, None
    for _ in range(attempts):
        ratio, theta = rng.uniform(1.0, 2.5), rng.uniform(0, np.pi)
        a, b = np.sqrt(area * ratio / np.pi), np.sqrt(area / (np.pi * ratio))
        cx, cy = rng.uniform(0, size, 2)
        dx, dy = xx - cx, yy - cy
        u = dx * np.cos(theta) + dy * np.sin(theta)
        v = -dx * np.sin(theta) + dy * np.cos(theta)
        m = (u / a) ** 2 + (v / b) ** 2 <= 1
        if m.sum() < 0.95 * area:          # clipped by the image edge: area would not match
            continue
        overlap = int((m & target).sum())
        if best is None or overlap < best_overlap:
            best, best_overlap = m, overlap
    if best is None:                        # fall back to a circle that fits inside the image
        r = np.sqrt(area / np.pi)
        lo, hi = min(r, size / 2), max(size - r, size / 2)
        cx, cy = rng.uniform(lo, hi, 2)
        best = (xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2
    return best


def random_matched_anywhere(mask: np.ndarray, rng, attempts: int = 50) -> np.ndarray:
    """Random ellipse with (nearly) the same area as `mask`, centred uniformly at random.

    Unlike random_area_matched it does not try to avoid any region: it answers "how much does hiding an
    equally large piece of the image change the prediction, wherever it lands?". For very large masks
    (e.g. everything outside the thorax, about half the image) the ellipse is close to a circle.
    """
    size = mask.shape[0]
    area = int(mask.sum())
    if area == 0:
        return np.zeros_like(mask)
    yy, xx = np.mgrid[:size, :size]
    for _ in range(attempts):
        ratio, theta = rng.uniform(1.0, 2.5), rng.uniform(0, np.pi)
        a, b = np.sqrt(area * ratio / np.pi), np.sqrt(area / (np.pi * ratio))
        cx, cy = rng.uniform(0, size, 2)
        dx, dy = xx - cx, yy - cy
        u = dx * np.cos(theta) + dy * np.sin(theta)
        v = -dx * np.sin(theta) + dy * np.cos(theta)
        m = (u / a) ** 2 + (v / b) ** 2 <= 1
        if m.sum() >= 0.95 * area:          # not clipped by the image edge
            return m
    r = np.sqrt(area / np.pi)               # fall back to a circle that fits inside the image
    lo, hi = min(r, size / 2), max(size - r, size / 2)
    cx, cy = rng.uniform(lo, hi, 2)
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2


class ConditionMasks:
    """Produces the mask of any condition for a batch of cached images."""

    def __init__(self, region_cache, image_cache, seed: int = 42, border_frac: float = 0.10,
                 corner_frac: float = 0.20, bright_raw: float = 235.0):
        self.regions, self.images, self.seed = region_cache, image_cache, seed
        self.border = border_mask(border_frac)
        self.corners = corner_mask(corner_frac)
        self.bright_raw = bright_raw

    workers = 1   # set to >1 to build the random-ellipse control with a thread pool

    def batch(self, condition: str, finding, start: int, stop: int, placement: int = 0) -> np.ndarray:
        """Masks for the contiguous cache rows start..stop-1."""
        return self.for_rows(condition, finding, np.arange(start, stop), placement)

    def for_rows(self, condition: str, finding, rows, placement: int = 0) -> np.ndarray:
        """Masks for any list of cache rows. `placement` numbers the random-control draws (0 = Step 5's draw)."""
        rows = np.asarray(rows, dtype=np.int64)
        n = len(rows)
        regs = unpack_regions(np.asarray(self.regions[rows]))
        non_anatomical = ~regs["thoracic"]
        # Border and corners only hide NON-anatomical pixels, so they never touch the thorax.
        if condition == "border":
            return self.border & non_anatomical
        if condition == "corners":
            return self.corners & non_anatomical
        if condition == "nonanatomical":
            return non_anatomical
        if condition == "marker_text":
            raw = (np.asarray(self.images[rows], dtype=np.float32) / 1024.0 + 1.0) * 127.5
            bright = (raw >= self.bright_raw) & non_anatomical
            bright = ndi.binary_dilation(bright, structure=np.ones((1, 3, 3), dtype=bool)) & non_anatomical
            return bright | (self.corners & non_anatomical)
        if condition in CONTROL_CONDITIONS:
            base_name = condition[len("area_control_"):]
            base = self.for_rows(base_name, finding, rows, 0)
            code = 100 + GENERAL_CONDITIONS.index(base_name)

            def one_control(k):
                seed = [self.seed, int(rows[k]), code, int(placement)]
                return random_matched_anywhere(base[k], np.random.default_rng(seed))
            if self.workers > 1 and n > 1:
                with ThreadPoolExecutor(max_workers=self.workers) as pool:
                    return np.stack(list(pool.map(one_control, range(n))))
            return np.stack([one_control(k) for k in range(n)])
        if finding not in TARGET_REGION:
            raise ValueError(f"condition '{condition}' needs one of {FINDINGS}, got {finding!r}")
        target = regs[TARGET_REGION[finding]]
        if condition == "target_masked":
            return target
        if condition == "target_only":
            return ~target
        if condition == "cross_masked":
            return regs[CROSS_REGION[finding]]
        if condition == "random_area_matched":
            code = FINDINGS.index(finding)
            def one(k):
                seed = [self.seed, int(rows[k]), code] + ([int(placement)] if placement else [])
                return random_area_matched(target[k], np.random.default_rng(seed))
            if self.workers > 1 and n > 1:
                with ThreadPoolExecutor(max_workers=self.workers) as pool:
                    return np.stack(list(pool.map(one, range(n))))
            return np.stack([one(k) for k in range(n)])
        raise ValueError(f"unknown condition '{condition}'")
