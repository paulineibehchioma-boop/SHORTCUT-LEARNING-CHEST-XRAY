import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from shortcut_cxr.ctr import cardiothoracic_ratio, horizontal_extent  # noqa: E402
from shortcut_cxr.extra_analyses import (  # noqa: E402
    fill_agreement, fill_robustness_tables, gradcam_masking_table, retained_discrimination_table,
    standardised_masking_table, target_vs_random_table, weighted_spearman_boots)
from shortcut_cxr.metrics import patient_weights  # noqa: E402
from shortcut_cxr.view_analysis import auc_point  # noqa: E402

from shortcut_cxr.findings import FINDINGS  # noqa: E402
COLS = {f: i for i, f in enumerate(FINDINGS)}
BASE = ("baseline",)


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeStore:
    """The two methods the analyses use: get(key, pos) -> (n, 3) scores and placements(fill, cond, fkey)."""

    def __init__(self, data: dict):
        self.data = data

    def get(self, key, pos):
        return self.data[key][np.asarray(pos)]

    def placements(self, fill, cond, fkey):
        return sorted(k[3] for k in self.data if k[:3] == (fill, cond, fkey) and len(k) == 4)


def study(n=1600, seed=0):
    rng = np.random.default_rng(seed)
    view = np.where(rng.random(n) < 0.5, "AP", "PA")
    rows = pd.DataFrame({"pos": np.arange(n), "patient_id": np.repeat(np.arange(n // 2), 2), "view": view,
                         **{f: (rng.random(n) < 0.3).astype(int) for f in COLS}})
    sig = np.column_stack([rows[f].to_numpy() * 2.0 + rng.normal(0, 1, n) for f in COLS])
    return rows, sig, rng


def store_where(rows, sig, rng, target_kills=True, fills=("black",)):
    """Black-fill scores: hiding the target removes the signal, random areas leave it (or the reverse)."""
    n = len(rows)
    base = 1 / (1 + np.exp(-sig))
    noise = lambda: 1 / (1 + np.exp(-rng.normal(0, 1, (n, len(COLS)))))              # noqa: E731
    d = {BASE: base}
    for fill in fills:
        d[(fill, "target_masked", "pneumonia_consolidation", 0)] = noise() if target_kills else base.copy()
        for f in COLS:
            d[(fill, "target_masked", f, 0)] = noise() if target_kills else base.copy()
            d[(fill, "target_only", f, 0)] = base.copy()
            d[(fill, "cross_masked", f, 0)] = base.copy()
            for q in range(3):
                d[(fill, "random_area_matched", f, q)] = base.copy() if target_kills else noise()
    return FakeStore(d)


class TargetVsRandomTests(unittest.TestCase):
    def test_a_target_that_matters_gives_a_positive_contrast_everywhere(self):
        rows, sig, rng = study()
        st = store_where(rows, sig, rng, target_kills=True)
        W = patient_weights(rows.patient_id, 80, 1)
        t = target_vs_random_table("m", rows, st, W, COLS, baseline_key=BASE)
        self.assertEqual(set(t.view_subset), {"all", "PA", "AP", "view_standardised"})
        for r in t.itertuples():
            self.assertGreater(r.dP_contrast_lo, 0, (r.finding, r.view_subset))
            self.assertGreater(r.auroc_loss_contrast_lo, 0.15, (r.finding, r.view_subset))

    def test_a_target_that_does_not_matter_gives_a_negative_contrast(self):
        rows, sig, rng = study()
        st = store_where(rows, sig, rng, target_kills=False)
        W = patient_weights(rows.patient_id, 80, 1)
        t = target_vs_random_table("m", rows, st, W, COLS, baseline_key=BASE)
        self.assertTrue((t.dP_contrast_hi < 0).all())
        self.assertTrue((t.auroc_loss_contrast_hi < 0).all())

    def test_contrast_is_the_difference_of_the_two_losses(self):
        rows, sig, rng = study(800)
        st = store_where(rows, sig, rng, target_kills=True)
        W = patient_weights(rows.patient_id, 40, 1)
        r = target_vs_random_table("m", rows, st, W, COLS, baseline_key=BASE).iloc[0]
        self.assertAlmostEqual(r.auroc_loss_contrast_est, r.auroc_loss_target_est - r.auroc_loss_random_est, places=12)
        self.assertAlmostEqual(r.dP_contrast_est, r.dP_target_est - r.dP_random_est, places=12)

    def test_too_few_positives_leave_the_auroc_blank_but_keep_the_probability(self):
        rows, sig, rng = study(400)
        rows["cardiomegaly"] = 0
        rows.loc[:3, "cardiomegaly"] = 1
        st = store_where(rows, sig, rng)
        W = patient_weights(rows.patient_id, 20, 1)
        t = target_vs_random_table("m", rows, st, W, COLS, baseline_key=BASE)
        c = t[(t.finding == "cardiomegaly") & (t.view_subset == "all")].iloc[0]
        self.assertTrue(np.isnan(c.auroc_loss_contrast_est))
        self.assertFalse(np.isnan(c.dP_contrast_est))


class StandardisedTests(unittest.TestCase):
    def test_a_pure_view_score_has_chance_standardised_auroc_and_nothing_to_lose(self):
        rows, sig, rng = study(2000)
        ap = (rows.view == "AP").to_numpy().astype(float)
        rows["pneumonia_consolidation"] = (rng.random(len(rows)) < np.where(ap == 1, 0.35, 0.05)).astype(int)
        viewscore = 1 / (1 + np.exp(-(ap * 3 - 1.5 + rng.normal(0, 0.1, len(rows)))))
        data = {BASE: np.column_stack([viewscore] * len(COLS))}
        for c in ("target_masked", "target_only", "cross_masked"):
            for f in COLS:
                data[("black", c, f, 0)] = np.full((len(rows), len(COLS)), 0.5)
        for f in COLS:
            for q in range(2):
                data[("black", "random_area_matched", f, q)] = np.full((len(rows), len(COLS)), 0.5)
        for c in ("border", "corners", "marker_text", "nonanatomical"):
            data[("black", c, "", 0)] = np.full((len(rows), len(COLS)), 0.5)
        W = patient_weights(rows.patient_id, 40, 1)
        t = standardised_masking_table("m", rows, FakeStore(data), W, COLS, baseline_key=BASE)
        p = t[(t.finding == "pneumonia_consolidation") & (t.condition == "target_masked")].iloc[0]
        self.assertLess(abs(p.auroc_base_standardised - 0.5), 0.05)
        self.assertLess(abs(p.auroc_loss_standardised_est), 0.05)
        self.assertEqual(int(t[t.condition.str.startswith("area_control")].shape[0]), 0)      # no controls in this fake


class FillRobustnessTests(unittest.TestCase):
    def test_agreement_and_disagreement_are_detected(self):
        rows, sig, rng = study(1600)
        W = patient_weights(rows.patient_id, 60, 1)
        same = store_where(rows, sig, rng, True, fills=("black", "mean_grey"))
        fpos = rows.pos.to_numpy()[::2]
        eff, con, agr = fill_robustness_tables("m", rows, same, W, COLS, fpos, fills=("black", "mean_grey"), baseline_key=BASE)
        self.assertEqual(set(con.fill), {"black", "mean_grey"})
        self.assertTrue(agr["probability_same_direction"].all() and agr["auroc_same_direction"].all())
        self.assertTrue(agr["probability_same_conclusion"].all())
        # now make the grey fill behave the opposite way
        opposite = store_where(rows, sig, rng, True, fills=("black",))
        flip = store_where(rows, sig, rng, False, fills=("mean_grey",))
        opposite.data.update(flip.data | {BASE: opposite.data[BASE]})
        _, con2, agr2 = fill_robustness_tables("m", rows, opposite, W, COLS, fpos, fills=("black", "mean_grey"), baseline_key=BASE)
        self.assertFalse(agr2["probability_same_direction"].any())
        self.assertFalse(agr2["auroc_same_conclusion"].any())

    def test_only_the_fill_subset_is_used(self):
        rows, sig, rng = study(1600)
        W = patient_weights(rows.patient_id, 20, 1)
        st = store_where(rows, sig, rng, True, fills=("black", "blur"))
        fpos = rows.pos.to_numpy()[:600]
        eff, con, _ = fill_robustness_tables("m", rows, st, W, COLS, fpos, fills=("black", "blur"), baseline_key=BASE)
        self.assertTrue((eff.n_images == 600).all())

    def test_agreement_needs_a_black_reference(self):
        self.assertEqual(len(fill_agreement(pd.DataFrame({"model": ["m"], "finding": ["f"], "fill": ["blur"],
                                                          "dP_contrast_est": [0.1], "dP_contrast_lo": [0.0], "dP_contrast_hi": [0.2],
                                                          "auroc_loss_contrast_est": [0.1], "auroc_loss_contrast_lo": [0.0],
                                                          "auroc_loss_contrast_hi": [0.2]}))), 0)


class RetainedTests(unittest.TestCase):
    def test_ratio_and_reliability_flag(self):
        rows, sig, rng = study(3000)
        base_strong = 1 / (1 + np.exp(-sig))
        degraded = 1 / (1 + np.exp(-(0.5 * sig + rng.normal(0, 1.2, sig.shape))))
        data = {BASE: base_strong}
        for c in ("target_masked", "target_only", "cross_masked"):
            for f in COLS:
                data[("black", c, f, 0)] = degraded
        for f in COLS:
            data[("black", "random_area_matched", f, 0)] = base_strong
        W = patient_weights(rows.patient_id, 40, 1)
        t = retained_discrimination_table("m", rows, FakeStore(data), W, COLS, baseline_key=BASE)
        r = t[(t.view_subset == "all") & (t.finding == "cardiomegaly") & (t.condition == "target_masked")].iloc[0]
        b, m = auc_point(rows.cardiomegaly.astype(bool).to_numpy(), base_strong[:, 1]), auc_point(rows.cardiomegaly.astype(bool).to_numpy(), degraded[:, 1])
        self.assertAlmostEqual(r.retained_est, (m - 0.5) / (b - 0.5), places=9)
        self.assertTrue(r.reliable)
        rnd = t[(t.view_subset == "all") & (t.finding == "cardiomegaly") & (t.condition == "random_area_matched")].iloc[0]
        self.assertAlmostEqual(rnd.retained_est, 1.0, places=9)
        # a baseline close to chance is flagged as unreliable
        weak = {BASE: 1 / (1 + np.exp(-(0.1 * sig + rng.normal(0, 1, sig.shape))))}      # AUROC close to 0.5
        for k, v in data.items():
            if k != BASE:
                weak[k] = v
        t2 = retained_discrimination_table("m", rows, FakeStore(weak), W, COLS, baseline_key=BASE)
        self.assertFalse(t2[(t2.view_subset == "all")].reliable.any())
        self.assertTrue((t2[(t2.view_subset == "all")].headroom < 0.10).all())


class GradcamLinkTests(unittest.TestCase):
    def test_weighted_spearman_matches_scipy_and_the_interval_covers_it(self):
        rng = np.random.default_rng(0)
        x = rng.normal(0, 1, 500)
        y = 0.6 * x + rng.normal(0, 1, 500)
        W = patient_weights(np.arange(500), 200, 1)
        point, boots = weighted_spearman_boots(x, y, W)
        self.assertAlmostEqual(point, sps.spearmanr(x, y).statistic, places=12)
        self.assertAlmostEqual(weighted_spearman_boots(x, y, np.ones((1, 500)))[1][0], point, places=9)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        self.assertTrue(lo < point < hi)

    def test_link_table_finds_a_planted_relationship_and_none_where_there_is_none(self):
        rows, sig, rng = study(3000)
        n = len(rows)
        base = np.full((n, len(COLS)), 0.7)
        enr = rng.uniform(0.2, 4.0, n)
        masked = base - 0.1 * enr[:, None] / 4 + rng.normal(0, 0.01, (n, len(COLS)))          # drop grows with E_target
        data = {BASE: base}
        for f in COLS:
            data[("black", "target_masked", f, 0)] = masked
        data[("black", "nonanatomical", "", 0)] = base + rng.normal(0, 0.05, (n, len(COLS)))      # no link with E_outside
        per = pd.DataFrame({"model": "m", "finding": "cardiomegaly", "pos": np.arange(n), "cam_zero": False,
                            "E_target": enr, "E_outside": rng.uniform(0, 2, n)})
        W = patient_weights(rows.patient_id, 100, 1)
        t = gradcam_masking_table("m", rows, FakeStore(data), W, COLS, per, baseline_key=BASE)
        tgt = t[(t.finding == "cardiomegaly") & (t.region == "target")].iloc[0]
        out = t[(t.finding == "cardiomegaly") & (t.region != "target")].iloc[0]
        self.assertGreater(tgt.spearman_lo, 0.9)
        self.assertLess(abs(out.spearman_est), 0.12)
        self.assertEqual(int(tgt.n_positive_images), int(rows.cardiomegaly.sum()))


class CtrTests(unittest.TestCase):
    def test_extent_and_ratio(self):
        h = np.zeros((3, 64, 64), bool)
        h[0, 20:40, 10:30] = True
        h[1, 20:40, 5:50] = True
        l = np.zeros((3, 64, 64), bool)
        l[:, 5:60, 2:62] = True
        self.assertTrue(np.allclose(horizontal_extent(h)[:2], [20, 45]))
        self.assertTrue(np.isnan(horizontal_extent(h)[2]))
        r = cardiothoracic_ratio(h, l)
        self.assertAlmostEqual(r[0], 20 / 60)
        self.assertAlmostEqual(r[1], 45 / 60)
        self.assertTrue(np.isnan(r[2]))

    def test_ctr_table_and_baseline_on_a_planted_heart_size_effect(self):
        from shortcut_cxr.conditions import GRID, pack_regions
        step = load(ROOT / "scripts" / "step5b_cardiothoracic_ratio.py")
        rng = np.random.default_rng(0)
        n = 600
        y = (rng.random(n) < 0.3).astype(int)
        packed = np.zeros((n, 4, GRID, GRID // 8), dtype=np.uint8)
        for i in range(n):
            heart = np.zeros((GRID, GRID), bool)
            w = int(rng.normal(95 if y[i] else 70, 6))                    # enlarged hearts are wider
            heart[100:150, 112 - w // 2:112 + w // 2] = True
            lung = np.zeros((GRID, GRID), bool)
            lung[40:190, 20:204] = True
            packed[i] = pack_regions({"lung": lung, "cardiac": heart, "pleural": lung, "thoracic": lung})
        rows = pd.DataFrame({"pos": np.arange(n), "image_id": [f"i{k}" for k in range(n)], "patient_id": np.arange(n),
                             "view": np.where(np.arange(n) % 3 == 0, "AP", "PA"), "cardiomegaly": y})
        t = step.ctr_table(rows, packed)
        self.assertEqual(len(t), n)
        W = patient_weights(rows.patient_id, 60, 1)
        scores = {"good": y + rng.normal(0, 0.3, n), "useless": rng.normal(0, 1, n)}
        b = step.baseline_table(t, W, scores).set_index(["score", "view_subset"])
        self.assertGreater(b.loc[("CTR (heart width / lung width)", "PA"), "auroc_lo"], 0.9)
        self.assertGreater(b.loc[("model useless", "PA"), "diff_vs_ctr_hi"] * -1, 0.3)       # the useless model is far worse
        p = step.plausibility(t)
        pos = p[(p.view_subset == "PA") & (p.label == "positive")].iloc[0]
        neg = p[(p.view_subset == "PA") & (p.label == "negative")].iloc[0]
        self.assertGreater(pos.ctr_median, neg.ctr_median)
        self.assertEqual(pos.share_missing, 0.0)


class BuildRegionsTests(unittest.TestCase):
    def test_step5b_can_rebuild_the_heart_masks_from_a_chexmask_style_csv(self):
        from test_step6 import encode_rle
        step = load(ROOT / "scripts" / "step5b_cardiothoracic_ratio.py")
        rng = np.random.default_rng(0)
        n, size = 120, 256
        y = (rng.random(n) < 0.35).astype(int)
        names = [f"img{i:04d}.png" for i in range(n)]
        recs = []
        for i in range(n):
            left = np.zeros((size, size), bool)
            right = np.zeros((size, size), bool)
            heart = np.zeros((size, size), bool)
            left[50:220, 20:120] = True
            right[50:220, 136:236] = True
            w = int(rng.normal(110 if y[i] else 80, 5))
            heart[120:190, 128 - w // 2:128 + w // 2] = True
            recs.append({"Image Index": names[i], "Left Lung": encode_rle(left), "Right Lung": encode_rle(right),
                         "Heart": encode_rle(heart), "Height": size, "Width": size})
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            work = tmp / "work"
            (work / "tables").mkdir(parents=True)
            (work / "masking").mkdir()
            pd.DataFrame(recs).to_csv(tmp / "mask.csv", index=False)
            pd.DataFrame({"image_id": names, "role": "test", "patient_id": np.arange(n)}).to_csv(work / "tables" / "nih_eval_index.csv", index=False)
            pd.DataFrame({"image_id": names, "dice_mean": 0.9}).to_csv(work / "tables" / "nih_dice.csv", index=False)
            pd.DataFrame({"pos": np.arange(n), "image_id": names, "patient_id": np.arange(n),
                          "view": np.where(np.arange(n) % 3 == 0, "AP", "PA"), "cardiomegaly": y}).to_csv(work / "masking" / "rows.csv", index=False)
            code = step.main(["--build-regions", "--mask-csv", str(tmp / "mask.csv"), "--work-dir", str(work),
                              "--cache-dir", str(work / "cache"), "--boot", "30", "--weights", "none"])
            self.assertEqual(code, 0)
            self.assertTrue((work / "cache" / "regions_224_packed.npy").exists())
            ctr = pd.read_csv(work / "results" / "cardiothoracic_ratio.csv")
            self.assertEqual(len(ctr), n)
            self.assertGreater(ctr[ctr.cardiomegaly == 1].ctr.median(), ctr[ctr.cardiomegaly == 0].ctr.median())
            b = pd.read_csv(work / "results" / "ctr_baseline.csv")
            pa = b[(b.view_subset == "PA") & b.score.str.startswith("CTR")].iloc[0]
            self.assertGreater(pa.auroc_lo, 0.9)
            # without the flag and without a cache the script says what to do instead of failing obscurely
            self.assertEqual(step.main(["--work-dir", str(work), "--cache-dir", str(tmp / "nowhere"), "--weights", "none"]), 1)


class EndToEnd(unittest.TestCase):
    def test_steps_8c_5b_9b_and_the_report_on_a_synthetic_study(self):
        from test_step9 import build_study
        with tempfile.TemporaryDirectory() as tmp:
            work = build_study(Path(tmp))
            c = load(ROOT / "scripts" / "step8c_extra_analyses.py")
            self.assertEqual(c.main(["--weights", "chex", "pc", "mimic_ch", "--work-dir", str(work), "--boot", "30"]), 0)
            res = work / "results"
            for f in ("target_vs_random_auroc", "masking_standardised", "fill_robustness_effects", "fill_robustness_contrasts",
                      "fill_robustness_agreement", "retained_discrimination", "gradcam_masking_link"):
                self.assertTrue((res / f"{f}.csv").exists(), f)
            tv = pd.read_csv(res / "target_vs_random_auroc.csv")
            self.assertEqual(set(tv.model), {"chex", "pc", "mimic_ch"})
            fc = pd.read_csv(res / "fill_robustness_contrasts.csv")
            self.assertEqual(set(fc.fill), {"black", "mean_grey", "blur"})
            # CTR from the synthetic region cache
            s5 = load(ROOT / "scripts" / "step5b_cardiothoracic_ratio.py")
            self.assertEqual(s5.main(["--work-dir", str(work), "--cache-dir", str(work / "cache"), "--boot", "30"]), 0)
            self.assertTrue((res / "ctr_baseline.csv").exists() and (res / "cardiothoracic_ratio.csv").exists())
            # AUROC columns of family S in Step 8
            st = pd.read_csv(res / "stats_paired_tests.csv")
            s = st[(st.family == "S") & (st.subset == "all")]
            self.assertTrue(s.delta_auroc.notna().all() and s.p_auc_holm.notna().all())
            # run record
            rr = load(ROOT / "scripts" / "step9b_run_record.py")
            self.assertEqual(rr.main(["--work-dir", str(work)]), 0)
            rec = json.loads((work / "report" / "run_record.json").read_text())
            for k in ("packages", "seed", "code", "counts", "results_sha256", "thresholds_fixed_on_nih_validation"):
                self.assertIn(k, rec)
            self.assertEqual(rec["seed"], 42)
            self.assertEqual(len(rec["code"]["tree_sha256"]), 64)
            self.assertIn("target_vs_random_auroc.csv", rec["results_sha256"])
            self.assertTrue((work / "report" / "run_record.md").exists())
            # report
            rep = load(ROOT / "scripts" / "step9_report.py")
            self.assertEqual(rep.main(["--work-dir", str(work)]), 0)
            manifest = json.loads((work / "report" / "manifest.json").read_text())
            self.assertEqual(manifest["skipped"], [])
            for t in ("T17_target_vs_random_by_view", "T18_masking_view_standardised", "T19_fill_robustness",
                      "T20_retained_discrimination", "T21_gradcam_vs_masking", "T22_cardiothoracic_ratio_baseline"):
                self.assertTrue((work / "report" / "tables" / f"{t}.csv").exists(), t)
            for f in ("F12_target_vs_random_by_view", "F13_fill_robustness", "F14_cardiothoracic_ratio_vs_models",
                      "F15_gradcam_vs_masking"):
                self.assertGreater((work / "report" / "figures" / f"{f}.png").stat().st_size, 5000, f)


if __name__ == "__main__":
    unittest.main()
