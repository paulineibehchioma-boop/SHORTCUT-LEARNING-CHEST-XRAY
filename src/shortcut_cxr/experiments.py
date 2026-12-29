"""Masking experiments (Chapter Three, Sections 3.8.3 to 3.8.9).

A "pass" is one way of presenting every image to the models: baseline, or one masking condition
(+ finding, random placement, fill). Every pass is run for every frozen model and the three target
probabilities are saved per image, so ΔP, ΔAUROC and every later statistic can be recomputed from
the saved files alone.

Work is done in shards of images. A finished shard is saved at once and skipped on a rerun, so an
interrupted Kaggle session can simply be restarted.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .conditions import CONTROL_CONDITIONS, FINDING_CONDITIONS, FINDINGS, GENERAL_CONDITIONS
from .fills import DEFAULT_SIGMA, blur_batch, fill_images
from .models_xrv import raw_from_outputs, scores_from_raw

from .findings import FINDINGS as _F  # noqa: E402
TARGET_COLS = list(_F)
BASELINE_KEY = ("black", "baseline", "", 0)
NON_RANDOM_FINDING_CONDITIONS = [c for c in FINDING_CONDITIONS if c != "random_area_matched"]


# ---------------------------------------------------------------- the list of passes
def _frame(rows) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["fill", "condition", "finding", "placement"])
    df.insert(0, "pass_id", np.arange(len(df)))
    return df


def main_passes(placements: int = 5) -> pd.DataFrame:
    """Baseline + every condition, black fill (the primary analysis)."""
    rows = [BASELINE_KEY]
    for finding in FINDINGS:
        rows += [("black", c, finding, 0) for c in NON_RANDOM_FINDING_CONDITIONS]
        rows += [("black", "random_area_matched", finding, p) for p in range(placements)]
    rows += [("black", c, "", 0) for c in GENERAL_CONDITIONS]
    return _frame(rows)


def alt_passes(fills=("mean_grey", "blur"), placements: int = 5) -> pd.DataFrame:
    """The finding-specific conditions again under the other fills (robustness check, Section 3.8.7)."""
    rows = []
    for fill in fills:
        for finding in FINDINGS:
            rows += [(fill, c, finding, 0) for c in NON_RANDOM_FINDING_CONDITIONS]
            rows += [(fill, "random_area_matched", finding, p) for p in range(placements)]
    return _frame(rows)


def control_passes(placements: int = 3) -> pd.DataFrame:
    """Area-matched random controls for the four non-anatomical conditions (black fill, not finding-specific)."""
    return _frame([("black", c, "", p) for c in CONTROL_CONDITIONS for p in range(placements)])


def _groups(passes: pd.DataFrame):
    """Passes that share one mask (same condition, finding, placement) differ only in fill."""
    groups = {}
    for r in passes.itertuples(index=False):
        groups.setdefault((r.condition, r.finding, int(r.placement)), []).append((int(r.pass_id), r.fill))
    return [(c, f, p, fills) for (c, f, p), fills in groups.items()]


# ---------------------------------------------------------------- running
def _save_atomic(path: Path, **arrays):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)
    os.replace(tmp, path)


class TimeBudgetReached(Exception):
    """Raised between two shards when the allowed running time is used up; every finished shard is already on disk."""


def run_phase(phase: str, rows, passes: pd.DataFrame, masker, images, models: dict, shard_dir,
              shard_size: int = 512, batch_size: int = 128, sigma: float = DEFAULT_SIGMA, log=None,
              stop_at: float | None = None) -> int:
    """Score every pass for every model. models = {name: (predict_fn, pathologies)}.

    Returns the number of shards computed in this call (finished shards from earlier calls are skipped).
    """
    log = log or (lambda s: print(s, flush=True))
    rows = np.asarray(rows, dtype=np.int64)
    shard_dir = Path(shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)
    groups = _groups(passes)
    need_blur = bool((passes["fill"] == "blur").any())
    n_shards = (len(rows) + shard_size - 1) // shard_size
    done, started, checked = 0, time.time(), False
    for k in range(n_shards):
        path = shard_dir / f"{phase}_{k:05d}.npz"
        shard_rows = rows[k * shard_size:(k + 1) * shard_size]
        if path.exists():
            if not checked:                      # one finished shard must fit this run (same findings, passes, models)
                checked = True
                with np.load(path) as z:
                    have, want = z["scores"].shape, (len(passes), len(shard_rows), len(models), len(TARGET_COLS))
                if have != want:
                    raise ValueError(
                        f"The finished shard {path.name} has shape {have} but this run needs {want}. It was made with a "
                        "different list of findings or settings. Delete the shards folder (or do not attach the old "
                        "output) and run Step 6 again.")
            continue
        scores = np.zeros((len(passes), len(shard_rows), len(models), len(TARGET_COLS)), dtype=np.float32)
        for b in range(0, len(shard_rows), batch_size):
            rb = shard_rows[b:b + batch_size]
            imgs = np.asarray(images[rb], dtype=np.float32)
            blurred = blur_batch(imgs, sigma) if need_blur else None
            for condition, finding, placement, fills in groups:
                mask = None if condition == "baseline" else masker.for_rows(condition, finding or None, rb, placement)
                for pass_id, fill in fills:
                    x = imgs if mask is None else fill_images(imgs, mask, fill, blurred, sigma)
                    x = np.ascontiguousarray(x[:, None])
                    for m, (predict_fn, pathologies) in enumerate(models.values()):
                        out = scores_from_raw(raw_from_outputs(predict_fn(x), pathologies))
                        scores[pass_id, b:b + len(rb), m] = out[TARGET_COLS].to_numpy(dtype=np.float32)
        _save_atomic(path, scores=scores, rows=shard_rows)
        done += 1
        elapsed = time.time() - started
        remaining = n_shards - k - 1
        log(f"  [{phase}] shard {k + 1}/{n_shards} saved | {elapsed / 60:.1f} min elapsed, "
            f"about {elapsed / done * remaining / 60:.1f} min left")
        if stop_at is not None and remaining > 0 and time.time() >= stop_at:
            raise TimeBudgetReached(f"[{phase}] stopped after shard {k + 1}/{n_shards}: the time budget is used up")
    return done


def assemble_phase(phase: str, rows, passes: pd.DataFrame, model_names, shard_dir, out_dir) -> dict:
    """Join the shards into one file per model: {phase}_{model}.npz with scores (passes, images, findings)."""
    rows = np.asarray(rows, dtype=np.int64)
    shard_dir, out_dir = Path(shard_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(shard_dir.glob(f"{phase}_*.npz"))
    if not files:
        raise FileNotFoundError(f"no shards for phase '{phase}' in {shard_dir}")
    parts, got_rows = [], []
    for f in files:
        with np.load(f) as z:
            parts.append(z["scores"])
            got_rows.append(z["rows"])
    scores = np.concatenate(parts, axis=1)
    got = np.concatenate(got_rows)
    if not np.array_equal(got, rows):
        raise ValueError(f"shards of phase '{phase}' do not match the requested rows "
                         "(different --limit / --alt-images / --min-dice than the run that made them?)")
    passes.to_csv(out_dir / f"passes_{phase}.csv", index=False)
    paths = {}
    for m, name in enumerate(model_names):
        p = out_dir / f"{phase}_{name}.npz"
        np.savez_compressed(p, scores=scores[:, :, m, :], pos=rows)
        paths[name] = p
    return paths


def baseline_check(model_scores: np.ndarray, rows, baseline_csv, passes: pd.DataFrame) -> float:
    """Largest absolute difference between the baseline pass here and the Step 3 baseline predictions."""
    ref = pd.read_csv(baseline_csv)[TARGET_COLS].to_numpy(dtype=np.float32)[np.asarray(rows)]
    pid = int(passes.index[(passes.condition == "baseline")][0])
    return float(np.abs(model_scores[pid] - ref).max())
