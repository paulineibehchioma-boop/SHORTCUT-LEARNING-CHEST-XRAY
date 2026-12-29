"""224 x 224 image cache (Chapter Three, Section 3.7).

Each evaluation image is decoded, normalised, centre-cropped and resized ONCE and stored.
Baseline and every masked condition are then run from this cache, so all conditions see
exactly the same pixels except where a mask is applied.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from .models_xrv import INPUT_SIZE, load_raw_image, prepare_image, raw_from_outputs, scores_from_raw


def build_cache(paths, cache_file, transform=None, size: int = INPUT_SIZE, workers: int = 4,
                chunk: int = 256, progress_every: int = 0):
    """Write an array of shape (N, size, size), float16, with one prepared image per path."""
    paths = list(paths)
    arr = np.lib.format.open_memmap(str(cache_file), mode="w+", dtype=np.float16, shape=(len(paths), size, size))

    def prep(path):
        return prepare_image(load_raw_image(path), transform=transform)[0]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for k, start in enumerate(range(0, len(paths), chunk)):
            block = np.stack(list(pool.map(prep, paths[start:start + chunk])))
            arr[start:start + len(block)] = block.astype(np.float16)
            if progress_every and (k + 1) % progress_every == 0:
                print(f"  cached {min(start + chunk, len(paths))} / {len(paths)}", flush=True)
    arr.flush()
    return cache_file


def open_cache(cache_file):
    return np.load(str(cache_file), mmap_mode="r")


def fill_value(fill: float = 0.0) -> float:
    """Raw 0..255 fill (0 = black) expressed on the model's -1024..1024 scale."""
    return (2.0 * fill / 255.0 - 1.0) * 1024.0


def predict_from_cache(cache, predict_fn, pathologies, mask_fn=None, fill: float = 0.0, batch_size: int = 128):
    """Run a model over the whole cache. mask_fn(start, stop) -> bool array (B, 224, 224) or None."""
    outputs = []
    fv = fill_value(fill)
    for start in range(0, len(cache), batch_size):
        stop = min(start + batch_size, len(cache))
        batch = np.asarray(cache[start:stop], dtype=np.float32)[:, None]
        if mask_fn is not None:
            mask = mask_fn(start, stop)
            if mask is not None:
                mask = np.asarray(mask, dtype=bool)
                if mask.shape != (stop - start,) + batch.shape[2:]:
                    raise ValueError(f"mask shape {mask.shape} does not match batch {batch.shape}")
                batch[:, 0][mask] = fv
        outputs.append(np.asarray(predict_fn(batch)))
    raw = raw_from_outputs(np.vstack(outputs), pathologies)
    return pd.concat([raw, scores_from_raw(raw)], axis=1)


def sample_validation_patients(trainval: pd.DataFrame, n_images: int, seed: int) -> pd.DataFrame:
    """Random patient-level sample of at least n_images images (no patient is split)."""
    sizes = trainval.groupby("patient_id").size()
    patients = sizes.index.to_numpy().copy()
    np.random.default_rng(seed).shuffle(patients)
    chosen, total = [], 0
    for p in patients:
        chosen.append(p)
        total += int(sizes[p])
        if total >= n_images:
            break
    return trainval[trainval["patient_id"].isin(chosen)]
