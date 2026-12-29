"""Turn the saved per-image masking scores into the Step 6 results tables (Sections 3.8.9 and 3.10)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .conditions import FINDINGS, GENERAL_CONDITIONS
from .experiments import BASELINE_KEY, NON_RANDOM_FINDING_CONDITIONS, TARGET_COLS
from .masking_metrics import baseline_reference, condition_summary, no_finding_summary
from .metrics import patient_weights

KEY_CONDITIONS = NON_RANDOM_FINDING_CONDITIONS + ["random_area_matched"]
COL = {name: i for i, name in enumerate(TARGET_COLS)}
MIN_PER_CLASS = 20


class ScoreStore:
    """All saved passes of one model, found by (fill, condition, finding, placement)."""

    def __init__(self):
        self.items = {}

    def add_phase(self, pos: np.ndarray, scores: np.ndarray, passes: pd.DataFrame):
        for r in passes.itertuples(index=False):
            self.items[(r.fill, r.condition, r.finding if isinstance(r.finding, str) else "", int(r.placement))] = (
                np.asarray(pos), scores[int(r.pass_id)])

    def get(self, key, sample_pos) -> np.ndarray:
        pos, scores = self.items[key]
        idx = np.searchsorted(pos, sample_pos)
        if (idx >= len(pos)).any() or not np.array_equal(pos[idx], sample_pos):
            raise KeyError(f"pass {key} was not computed for every requested image")
        return scores[idx]

    def has(self, key) -> bool:
        return key in self.items

    def placements(self, fill, condition, finding) -> list:
        return sorted(k[3] for k in self.items if k[:3] == (fill, condition, finding))


def load_thresholds(baseline_metrics: pd.DataFrame, model: str) -> dict:
    """Fixed validation-set (Youden) thresholds from Step 3, per target finding."""
    use = baseline_metrics[(baseline_metrics["subset"] == "pass") & (baseline_metrics["model"] == model)]
    names = {f: ("cardiomegaly_all_views" if f == "cardiomegaly" else f) for f in TARGET_COLS}
    out = {}
    for finding, name in names.items():
        hit = use.loc[use["finding"] == name, "threshold"]
        if len(hit) != 1:
            raise KeyError(f"baseline_metrics.csv has no unique threshold for {model} / {name}")
        out[finding] = float(hit.iloc[0])
    return out


def summarise_model(model: str, store: ScoreStore, rows: pd.DataFrame, thresholds: dict,
                    boot: int = 1000, seed: int = 42, fill_subset_col: str = "in_fill_subset"):
    """Returns (summary table, No Finding table) for one model.

    rows: one row per analysed image, sorted by `pos`, with patient_id, view, the four labels and a
    boolean `in_fill_subset` column (the patient-level subset used for the extra fills).
    """
    samples = {"full_test": rows}
    if fill_subset_col in rows and rows[fill_subset_col].any():
        samples["fill_subset"] = rows[rows[fill_subset_col]]
    fills_of = {"full_test": ["black"], "fill_subset": ["black", "mean_grey", "blur"]}
    thr3 = np.array([thresholds[f] for f in TARGET_COLS])
    summary, nf_rows = [], []

    for sample, sub_all in samples.items():
        for view_subset in ("all", "PA"):
            sub = sub_all if view_subset == "all" else sub_all[sub_all["view"] == "PA"]
            if view_subset == "PA" and sample != "full_test":
                continue
            pos = sub["pos"].to_numpy()
            W = patient_weights(sub["patient_id"].to_numpy(), boot, seed)
            base3 = store.get(BASELINE_KEY, pos)
            for finding in FINDINGS:
                if view_subset == "PA" and finding != "cardiomegaly":
                    continue
                y = sub[finding].to_numpy().astype(bool)
                if y.sum() < MIN_PER_CLASS or (~y).sum() < MIN_PER_CLASS:
                    continue
                col = COL[finding]
                ref = baseline_reference(y, base3[:, col], thresholds[finding], W)
                for fill in fills_of[sample]:
                    conditions = [(c, finding) for c in KEY_CONDITIONS]
                    if fill == "black" and sample == "full_test":
                        conditions += [(c, "") for c in GENERAL_CONDITIONS]
                    for condition, fkey in conditions:
                        places = store.placements(fill, condition, fkey)
                        if not places:
                            continue
                        masked = [store.get((fill, condition, fkey, p), pos)[:, col] for p in places]
                        row = condition_summary(y, base3[:, col], masked, ref, W)
                        summary.append(dict(model=model, sample=sample, view_subset=view_subset, fill=fill,
                                            finding=finding, condition=condition, **row))
            if sample == "full_test" and view_subset == "all":
                y_nf = sub["no_finding"].to_numpy().astype(bool)
                for condition in ["baseline"] + GENERAL_CONDITIONS:
                    key = BASELINE_KEY if condition == "baseline" else ("black", condition, "", 0)
                    nf_rows.append(dict(model=model, condition=condition,
                                        **no_finding_summary(y_nf, store.get(key, pos), thr3, base3, W)))
    return pd.DataFrame(summary), pd.DataFrame(nf_rows)
