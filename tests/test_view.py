import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from shortcut_cxr.metrics import auc_weighted, patient_weights  # noqa: E402
from shortcut_cxr.stats import _structural_components  # noqa: E402
from shortcut_cxr.view_analysis import (  # noqa: E402
    analysis_role, auc_boots, auc_point, baseline_by_view_table, stratified_auc_boots, view_alone_table,
    view_signal_table)

from shortcut_cxr.findings import FINDINGS  # noqa: E402
COLS = {f: i for i, f in enumerate(FINDINGS)}


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def confounded_rows(n=4000, seed=0):
    """Label depends on view only; the score is just the view (plus noise): a pure confounder."""
    rng = np.random.default_rng(seed)
    view = np.where(rng.random(n) < 0.5, "AP", "PA")
    ap = view == "AP"
    lab = rng.random(n) < np.where(ap, 0.25, 0.05)
    rows = pd.DataFrame({"patient_id": np.repeat(np.arange(n // 2), 2), "view": view,
                         "pneumonia_consolidation": lab.astype(int), "cardiomegaly": (rng.random(n) < 0.1).astype(int),
                         "pleural_effusion": (rng.random(n) < 0.2).astype(int), "pos": np.arange(n),
                         **{f: (rng.random(n) < 0.1).astype(int) for f in FINDINGS[3:]}})
    score = ap.astype(float) + rng.normal(0, 0.05, n)          # carries the view and nothing else
    base3 = np.column_stack([score] + [rng.random(n) for _ in FINDINGS[1:]])
    return rows, base3


class FastAucTests(unittest.TestCase):
    def test_matches_the_slow_bootstrap_exactly_with_ties(self):
        rng = np.random.default_rng(1)
        n = 800
        y = rng.random(n) < 0.2
        s = np.round(rng.normal(0, 1, n) + 0.7 * y, 1)
        W = patient_weights(np.repeat(np.arange(n // 2), 2), 30, 3)
        slow = np.array([auc_weighted(y, s, w) for w in W])
        self.assertTrue(np.allclose(auc_boots(y, s, W), slow, atol=1e-12))

    def test_chunking_does_not_change_anything(self):
        rng = np.random.default_rng(2)
        y = rng.random(500) < 0.3
        s = rng.normal(0, 1, 500)
        W = patient_weights(np.arange(500), 45, 1)
        self.assertTrue(np.allclose(auc_boots(y, s, W, chunk=7), auc_boots(y, s, W, chunk=1000)))

    def test_point_estimate_matches_the_textbook_auc(self):
        rng = np.random.default_rng(3)
        y = rng.random(600) < 0.3
        s = np.round(rng.normal(0, 1, 600) + y, 1)
        self.assertAlmostEqual(auc_point(y, s), _structural_components(y, s)[0], places=12)

    def test_degenerate_resamples_give_nan(self):
        y = np.array([1, 0, 0, 0], dtype=bool)
        W = np.array([[0, 1, 1, 1], [1, 1, 1, 1]], dtype=float)         # first resample has no positive
        out = auc_boots(y, np.array([0.9, 0.1, 0.2, 0.3]), W)
        self.assertTrue(np.isnan(out[0]) and out[1] == 1.0)


class ViewConfoundingTests(unittest.TestCase):
    def test_a_pure_view_score_looks_good_pooled_but_is_chance_within_a_view(self):
        rows, base3 = confounded_rows()
        W = patient_weights(rows.patient_id, 60, 1)
        t = baseline_by_view_table("m", rows, base3, W, COLS)
        g = t[t.finding == "pneumonia_consolidation"].set_index("view_subset")
        self.assertGreater(g.loc["all", "auroc_est"], 0.65)               # the view mix flatters the pooled AUROC
        self.assertLess(abs(g.loc["view_standardised", "auroc_est"] - 0.5), 0.04)
        self.assertGreater(g.loc["pooled_minus_standardised", "auroc_lo"], 0.1)    # and the CI excludes 0
        self.assertLess(abs(g.loc["PA", "auroc_est"] - 0.5), 0.1)

    def test_standardised_auc_equals_the_manual_formula(self):
        rng = np.random.default_rng(4)
        n = 900
        view = np.where(rng.random(n) < 0.4, "AP", "PA")
        y = rng.random(n) < np.where(view == "AP", 0.3, 0.1)
        s = np.round(rng.normal(0, 1, n) + 0.8 * y, 1)
        got = stratified_auc_boots(y, s, view, np.ones((1, n)))[0][0]
        num = den = 0.0
        for v in ("AP", "PA"):
            sel = view == v
            npos, nneg = y[sel].sum(), (~y[sel]).sum()
            num += npos * nneg * _structural_components(y[sel], s[sel])[0]
            den += npos * nneg
        self.assertAlmostEqual(got, num / den, places=12)

    def test_with_one_view_the_standardised_auc_is_the_plain_auc(self):
        rng = np.random.default_rng(5)
        y = rng.random(300) < 0.3
        s = rng.normal(0, 1, 300) + y
        got = stratified_auc_boots(y, s, np.array(["PA"] * 300), np.ones((1, 300)))[0][0]
        self.assertAlmostEqual(got, auc_point(y, s), places=12)

    def test_table_layout_and_roles(self):
        rows, base3 = confounded_rows(1200)
        W = patient_weights(rows.patient_id, 20, 1)
        t = baseline_by_view_table("m", rows, base3, W, COLS)
        self.assertEqual(set(t.view_subset), {"all", "PA", "AP", "AP_minus_PA", "view_standardised",
                                              "pooled_minus_standardised"})
        c = t[t.finding == "cardiomegaly"].set_index("view_subset")
        self.assertEqual(c.loc["PA", "analysis_role"], "primary")
        self.assertEqual(c.loc["all", "analysis_role"], "secondary")
        self.assertEqual(analysis_role("pleural_effusion", "all"), "primary")
        self.assertTrue(analysis_role("pleural_effusion", "PA").startswith("secondary"))

    def test_paired_difference_uses_the_same_resamples(self):
        rows, base3 = confounded_rows(1200)
        W = patient_weights(rows.patient_id, 40, 1)
        t = baseline_by_view_table("m", rows, base3, W, COLS).set_index(["finding", "view_subset"])
        r = t.loc[("pneumonia_consolidation", "AP_minus_PA")]
        self.assertAlmostEqual(r.auroc_est, t.loc[("pneumonia_consolidation", "AP"), "auroc_est"]
                               - t.loc[("pneumonia_consolidation", "PA"), "auroc_est"], places=12)
        self.assertLessEqual(r.auroc_lo, r.auroc_est)
        self.assertGreaterEqual(r.auroc_hi, r.auroc_est)


class ViewAloneTests(unittest.TestCase):
    def test_prevalence_and_auroc_of_the_view_indicator(self):
        rows, _ = confounded_rows()
        W = patient_weights(rows.patient_id, 60, 1)
        t = view_alone_table(rows, W).set_index("finding")
        r = t.loc["pneumonia_consolidation"]
        ap = (rows.view == "AP").to_numpy()
        y = rows["pneumonia_consolidation"].astype(bool).to_numpy()
        self.assertAlmostEqual(r.prevalence_AP, y[ap].mean())
        self.assertAlmostEqual(r.prevalence_PA, y[~ap].mean())
        self.assertAlmostEqual(r.auroc_view_alone, _structural_components(y, ap.astype(float))[0], places=12)
        self.assertGreater(r.prevalence_ratio_AP_over_PA, 3)
        self.assertGreater(r.auroc_view_alone_lo, 0.6)
        self.assertLess(abs(t.loc["cardiomegaly", "auroc_view_alone"] - 0.5), 0.04)     # unrelated finding: chance

    def test_view_signal_in_a_score(self):
        rows, base3 = confounded_rows()
        W = patient_weights(rows.patient_id, 40, 1)
        t = view_signal_table("m", rows, base3, W, COLS).set_index("finding")
        self.assertGreater(t.loc["pneumonia_consolidation", "auroc_score_predicts_AP_all"], 0.99)
        self.assertGreater(t.loc["pneumonia_consolidation", "auroc_score_predicts_AP_negatives"], 0.99)
        self.assertLess(abs(t.loc["cardiomegaly", "auroc_score_predicts_AP_all"] - 0.5), 0.05)   # random score


class EndToEnd(unittest.TestCase):
    def test_step8b_finds_a_shortcut_that_exists_only_in_ap_images(self):
        from test_controls import make_work
        from test_step6 import PATHS, Synthetic, window_model

        slice_ = (slice(0, 20), slice(0, 20))

        def ap_corner_model(batch):
            out = window_model(batch)
            mean = batch[:, 0, slice_[0], slice_[1]].mean(axis=(1, 2))
            out[:, PATHS.index("Cardiomegaly")] = 1 / (1 + np.exp(-((mean + 300.0 - 60.0) / 15.0)))
            return out

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            syn = Synthetic(tmp, n=300, offset=6)
            view_ap = (np.arange(syn.offset + syn.n) % 3 == 0)
            amp = np.random.default_rng(3).uniform(30, 70, len(view_ap)) * syn.labels["cardiomegaly"] * view_ap
            syn.images[:, slice_[0], slice_[1]] = (syn.images[:, slice_[0], slice_[1]].astype(np.float32)
                                                   + amp[:, None, None]).astype(np.float16)
            work, cache = make_work(tmp, syn)
            run = load(ROOT / "scripts" / "step6_run_masking.py")
            self.assertEqual(run.main(["--weights", "fake", "--work-dir", str(work), "--cache-dir", str(cache),
                                       "--placements", "2", "--control-placements", "3", "--alt-fills",
                                       "--shard-size", "64", "--batch-size", "32", "--workers", "2"],
                                      load_models_fn=lambda w, d: {"fake": (ap_corner_model, PATHS)}), 0)
            st = load(ROOT / "scripts" / "step8b_view_analysis.py")
            self.assertEqual(st.main(["--weights", "fake", "--work-dir", str(work), "--boot", "60"]), 0)
            res = work / "results"
            for f in ("view_alone", "view_baseline", "view_signal_in_scores", "view_masking", "view_nonanatomical_excess"):
                self.assertTrue((res / f"{f}.csv").exists(), f)
            exc = pd.read_csv(res / "view_nonanatomical_excess.csv")
            card = exc[exc.finding == "cardiomegaly"].set_index(["condition", "view"])
            for cond in ("border", "corners"):
                ap_row, pa_row, diff = card.loc[(cond, "AP")], card.loc[(cond, "PA")], card.loc[(cond, "AP_minus_PA")]
                self.assertGreater(ap_row.excess_abs_dP_lo, 0, cond)            # beats its control in AP images
                self.assertLess(pa_row.excess_abs_dP_est, 0.05, cond)           # essentially no effect in PA images
                self.assertGreater(diff.excess_abs_dP_lo, 0, cond)              # and the AP-PA difference excludes 0
                self.assertAlmostEqual(diff.excess_abs_dP_est, ap_row.excess_abs_dP_est - pa_row.excess_abs_dP_est, places=9)
            eff = pd.read_csv(res / "view_masking.csv")
            self.assertEqual(set(eff.view), {"PA", "AP", "AP_minus_PA"})
            self.assertIn("area_control_corners", set(eff.condition))
            # views split the images exactly
            e = eff[(eff.finding == "cardiomegaly") & (eff.condition == "border")].set_index("view")
            self.assertEqual(int(e.loc["PA", "n_images"]) + int(e.loc["AP", "n_images"]), 300)


if __name__ == "__main__":
    unittest.main()
