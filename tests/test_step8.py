import sys
import unittest
from pathlib import Path

import numpy as np
from scipy import stats as sps
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from shortcut_cxr.findings import FINDINGS  # noqa: E402

from shortcut_cxr.stats import (  # noqa: E402
    delong_independent, delong_paired, delong_vs_controls, holm_adjust, mannwhitney_independent, patient_means,
    rank_biserial_paired, shortcut_decision, wilcoxon_paired)


def naive_delong_paired(y, s1, s2):
    """Textbook DeLong (1988) written the slow way, as an independent reference."""
    y = np.asarray(y, dtype=bool)
    comps = []
    for s in (np.asarray(s1, float), np.asarray(s2, float)):
        sp, sn = s[y], s[~y]
        psi = (sp[:, None] > sn[None, :]) + 0.5 * (sp[:, None] == sn[None, :])
        comps.append((psi.mean(), psi.mean(axis=1), psi.mean(axis=0)))
    m, n = int(y.sum()), int((~y).sum())
    s10 = np.cov(np.vstack([comps[0][1], comps[1][1]]))
    s01 = np.cov(np.vstack([comps[0][2], comps[1][2]]))
    cov = s10 / m + s01 / n
    diff = comps[0][0] - comps[1][0]
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    z = diff / np.sqrt(var)
    return comps[0][0], comps[1][0], diff, np.sqrt(var), z, 2 * sps.norm.sf(abs(z))


def simulate(n=400, seed=0, gap=0.6, ties=True):
    rng = np.random.default_rng(seed)
    y = rng.random(n) < 0.3
    s1 = rng.normal(0, 1, n) + gap * y
    s2 = 0.7 * s1 + rng.normal(0, 0.8, n)          # correlated with s1, a worse score
    if ties:
        s1, s2 = np.round(s1, 1), np.round(s2, 1)
    return y, s1, s2


class DeLongAgainstReference(unittest.TestCase):
    def test_auc_matches_sklearn(self):
        y, s1, s2 = simulate()
        r = delong_paired(y, s1, s2)
        self.assertAlmostEqual(r["auc1"], roc_auc_score(y, s1), places=12)
        self.assertAlmostEqual(r["auc2"], roc_auc_score(y, s2), places=12)

    def test_paired_matches_textbook_delong(self):
        for seed in range(5):
            y, s1, s2 = simulate(seed=seed)
            a1, a2, diff, se, z, p = naive_delong_paired(y, s1, s2)
            r = delong_paired(y, s1, s2)
            self.assertAlmostEqual(r["diff"], diff, places=12)
            self.assertAlmostEqual(r["se"], se, places=10)
            self.assertAlmostEqual(r["z"], z, places=8)
            self.assertAlmostEqual(r["p"], p, places=8)

    def test_identical_scores_give_no_difference(self):
        y, s1, _ = simulate()
        r = delong_paired(y, s1, s1)
        self.assertEqual(r["diff"], 0.0)

    def test_independent_matches_textbook(self):
        y1, s1, _ = simulate(seed=1)
        y2, s2, _ = simulate(seed=2, gap=0.3)
        r = delong_independent(y1, s1, y2, s2)
        v = []
        for y, s in ((y1, s1), (y2, s2)):
            sp, sn = s[y], s[~y]
            psi = (sp[:, None] > sn[None, :]) + 0.5 * (sp[:, None] == sn[None, :])
            v.append(psi.mean(axis=1).var(ddof=1) / len(sp) + psi.mean(axis=0).var(ddof=1) / len(sn))
        z = (roc_auc_score(y1, s1) - roc_auc_score(y2, s2)) / np.sqrt(sum(v))
        self.assertAlmostEqual(r["z"], z, places=8)
        self.assertAlmostEqual(r["p"], 2 * sps.norm.sf(abs(z)), places=8)

    def test_unique_clusters_agree_with_classical(self):
        y, s1, s2 = simulate(n=1500, seed=3)
        a = delong_paired(y, s1, s2)
        b = delong_paired(y, s1, s2, groups=np.arange(len(y)))
        self.assertAlmostEqual(a["se"], b["se"], delta=0.01 * a["se"])

    def test_clusters_stop_clones_from_looking_independent(self):
        y, s1, s2 = simulate(n=600, seed=4)
        base = delong_paired(y, s1, s2)
        rep = 3                                       # every patient has 3 identical radiographs
        yy, a, b = (np.repeat(v, rep) for v in (y, s1, s2))
        pid = np.repeat(np.arange(len(y)), rep)
        naive = delong_paired(yy, a, b)
        clustered = delong_paired(yy, a, b, groups=pid)
        self.assertAlmostEqual(naive["se"], base["se"] / np.sqrt(rep), delta=0.05 * base["se"])
        self.assertAlmostEqual(clustered["se"], base["se"], delta=0.05 * base["se"])

    def test_p_values_are_roughly_uniform_under_the_null(self):
        rng = np.random.default_rng(11)
        hits = 0
        reps = 300
        for _ in range(reps):
            y = rng.random(300) < 0.3
            base = rng.normal(0, 1, 300) + 0.8 * y
            a = base + rng.normal(0, 0.5, 300)        # two equally good scores
            b = base + rng.normal(0, 0.5, 300)
            hits += delong_paired(y, a, b)["p"] < 0.05
        self.assertLess(abs(hits / reps - 0.05), 0.04)

    def test_zero_variance_case_is_handled(self):
        y = np.array([0, 0, 0, 1, 1, 1] * 10)
        good = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9] * 10)
        flat = np.full(60, 0.5)
        r = delong_paired(y, good, flat)
        self.assertEqual(r["diff"], 0.5)
        self.assertEqual(r["p"], 0.0)
        self.assertEqual(delong_paired(y, good, good)["p"], 1.0)

    def test_needs_both_classes(self):
        with self.assertRaises(ValueError):
            delong_paired([1, 1, 1], [0.1, 0.2, 0.3], [0.3, 0.2, 0.1])


class ControlComparisonTests(unittest.TestCase):
    def test_one_control_is_the_paired_delong(self):
        y, s1, s2 = simulate(seed=7)
        a = delong_vs_controls(y, s1, [s2])
        b = delong_paired(y, s1, s2)
        for k in ("auc1", "auc2", "diff", "se", "z", "p"):
            self.assertAlmostEqual(a[k], b[k], places=10)

    def test_identical_controls_equal_one_control(self):
        y, s1, s2 = simulate(seed=8)
        a = delong_vs_controls(y, s1, [s2, s2, s2])
        b = delong_vs_controls(y, s1, [s2])
        self.assertAlmostEqual(a["se"], b["se"], places=10)
        self.assertAlmostEqual(a["diff"], b["diff"], places=10)

    def test_matches_textbook_formula_for_the_averaged_control(self):
        y, s1, s2 = simulate(seed=9)
        rng = np.random.default_rng(3)
        s3 = np.round(0.5 * s1 + rng.normal(0, 1, len(y)), 1)
        yb = y.astype(bool)

        def comps(s):
            sp, sn = s[yb], s[~yb]
            psi = (sp[:, None] > sn[None, :]) + 0.5 * (sp[:, None] == sn[None, :])
            return psi.mean(), psi.mean(axis=1), psi.mean(axis=0)
        c1, c2, c3 = comps(s1), comps(s2), comps(s3)
        m, n = int(yb.sum()), int((~yb).sum())
        d10 = c1[1] - (c2[1] + c3[1]) / 2
        d01 = c1[2] - (c2[2] + c3[2]) / 2
        var = d10.var(ddof=1) / m + d01.var(ddof=1) / n
        diff = c1[0] - (c2[0] + c3[0]) / 2
        r = delong_vs_controls(y, s1, [s2, s3])
        self.assertAlmostEqual(r["diff"], diff, places=12)
        self.assertAlmostEqual(r["se"], np.sqrt(var), places=10)

    def test_a_worse_condition_than_the_controls_is_detected(self):
        y, s1, s2 = simulate(n=1500, seed=10, gap=1.2)
        worse = np.round(np.random.default_rng(0).normal(0, 1, len(y)), 1)       # no signal at all
        r = delong_vs_controls(y, worse, [s1, s2])
        self.assertLess(r["diff"], -0.2)
        self.assertLess(r["p"], 1e-6)

    def test_needs_a_control(self):
        y, s1, _ = simulate()
        with self.assertRaises(ValueError):
            delong_vs_controls(y, s1, [])


class RankTests(unittest.TestCase):
    def test_patient_means(self):
        self.assertTrue(np.allclose(patient_means([1, 3, 10], ["a", "a", "b"]), [2, 10]))

    def test_wilcoxon_matches_scipy_on_patient_means(self):
        rng = np.random.default_rng(0)
        pid = np.repeat(np.arange(200), 3)
        delta = rng.normal(0.02, 0.1, 600)
        r = wilcoxon_paired(delta, pid)
        ref = sps.wilcoxon(delta.reshape(200, 3).mean(axis=1))
        self.assertAlmostEqual(r["p"], ref.pvalue, places=12)
        self.assertEqual(r["n_patients"], 200)

    def test_rank_biserial_known_values(self):
        self.assertEqual(rank_biserial_paired([1, 2, 3]), 1.0)
        self.assertEqual(rank_biserial_paired([-1, -2, -3]), -1.0)
        self.assertAlmostEqual(rank_biserial_paired([1, -2, 3, -4]), (1 + 3 - 2 - 4) / 10)
        self.assertTrue(np.isnan(rank_biserial_paired([0, 0])))

    def test_wilcoxon_too_few_nonzero_gives_nan(self):
        r = wilcoxon_paired([0.0, 0.0, 0.1], [1, 2, 3])
        self.assertTrue(np.isnan(r["p"]))

    def test_mannwhitney_matches_scipy_and_effect_size(self):
        rng = np.random.default_rng(1)
        x, y = rng.normal(0.3, 1, 150), rng.normal(0, 1, 180)
        r = mannwhitney_independent(x, np.arange(150), y, np.arange(180))
        ref = sps.mannwhitneyu(x, y, alternative="two-sided")
        self.assertAlmostEqual(r["p"], ref.pvalue, places=12)
        self.assertAlmostEqual(r["prob_superiority"], ref.statistic / (150 * 180), places=12)
        self.assertAlmostEqual(r["rank_biserial"], 2 * r["prob_superiority"] - 1, places=12)


class HolmTests(unittest.TestCase):
    def test_worked_example(self):
        got = holm_adjust([0.01, 0.04, 0.03, 0.005])
        self.assertTrue(np.allclose(got, [0.03, 0.06, 0.06, 0.02]))

    def test_matches_the_definition_on_random_input(self):
        rng = np.random.default_rng(2)
        p = rng.random(40) ** 3
        m = len(p)
        order = np.argsort(p)
        ref = np.empty(m)
        run = 0.0
        for rank, i in enumerate(order):
            run = max(run, min(1.0, (m - rank) * p[i]))
            ref[i] = run
        self.assertTrue(np.allclose(holm_adjust(p), ref))

    def test_never_below_raw_and_capped_at_one(self):
        p = np.array([0.2, 0.9, 0.5])
        adj = holm_adjust(p)
        self.assertTrue((adj >= p).all() and (adj <= 1).all())

    def test_nan_is_ignored_and_kept(self):
        got = holm_adjust([0.01, np.nan, 0.04])
        self.assertTrue(np.isnan(got[1]))
        self.assertTrue(np.allclose(got[[0, 2]], [0.02, 0.04]))


class DecisionRuleTests(unittest.TestCase):
    def test_big_significant_probability_shift_is_flagged(self):
        r = shortcut_decision(0.001, 0.5, 0.12, 0.0, median_e_outside=1.4)
        self.assertTrue(r["flagged"] and r["flag_by_dp"] and not r["flag_by_auc"])
        self.assertIn("corroborated", r["decision"])

    def test_significant_but_small_is_not_flagged(self):
        self.assertFalse(shortcut_decision(0.001, 0.001, 0.04, 0.02)["flagged"])

    def test_big_but_not_significant_is_not_flagged(self):
        self.assertFalse(shortcut_decision(0.3, 0.4, 0.2, 0.2)["flagged"])

    def test_auc_route(self):
        r = shortcut_decision(0.5, 0.01, 0.01, 0.06)
        self.assertTrue(r["flagged"] and r["flag_by_auc"])
        self.assertIsNone(r["gradcam_corroborates"])

    def test_gradcam_alone_never_flags(self):
        r = shortcut_decision(0.9, 0.9, 0.0, 0.0, median_e_outside=3.0)
        self.assertFalse(r["flagged"])

    def test_effect_that_does_not_beat_the_control_is_not_flagged(self):
        r = shortcut_decision(0.001, 0.5, 0.20, 0.0, exceeds_control_dp=False, exceeds_control_auc=False)
        self.assertTrue(r["flagged_uncontrolled"])
        self.assertFalse(r["flagged"])
        self.assertIn("area-matched", r["decision"])

    def test_effect_that_beats_the_control_is_flagged(self):
        r = shortcut_decision(0.001, 0.5, 0.20, 0.0, exceeds_control_dp=True, exceeds_control_auc=False)
        self.assertTrue(r["flagged"] and r["flagged_uncontrolled"])

    def test_each_effect_must_beat_its_own_control(self):
        r = shortcut_decision(0.001, 0.001, 0.20, 0.0, exceeds_control_dp=False, exceeds_control_auc=True)
        self.assertFalse(r["flagged"])                      # the AUROC route is not big enough (0.0 < 0.05)
        r = shortcut_decision(0.001, 0.001, 0.01, 0.08, exceeds_control_dp=False, exceeds_control_auc=True)
        self.assertTrue(r["flagged"])

    def test_missing_control_keeps_the_old_rule(self):
        r = shortcut_decision(0.001, 0.5, 0.20, 0.0)
        self.assertEqual(r["flagged"], r["flagged_uncontrolled"])
        self.assertTrue(r["flagged"])

    def test_nan_p_values_do_not_flag(self):
        self.assertFalse(shortcut_decision(np.nan, np.nan, 0.5, 0.5)["flagged"])


class ScriptEndToEnd(unittest.TestCase):
    """Run the real Step 6 script on a synthetic study (signal sits in known windows), then Step 8."""

    def test_step8_on_a_synthetic_study(self):
        import importlib.util
        import tempfile
        import pandas as pd
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from test_step6 import PATHS, Synthetic, window_model
        from shortcut_cxr.cache import predict_from_cache
        from shortcut_cxr.conditions import ok_path

        def load(path):
            spec = importlib.util.spec_from_file_location(path.stem, path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            syn = Synthetic(tmp, n=300, offset=6)
            work, cache = tmp / "work", tmp / "work" / "cache"
            for d in ("tables", "predictions", "results", "cache"):
                (work / d).mkdir(parents=True)
            total = syn.offset + syn.n
            np.save(cache / "nih_224_f16.npy", syn.images)
            np.save(cache / "regions_224_packed.npy", np.asarray(syn.regions))
            np.save(ok_path(cache / "regions_224_packed.npy"), np.ones(total, dtype=bool))
            ids = [f"i{p}.png" for p in range(total)]
            index = pd.DataFrame({"image_id": ids, "patient_id": syn.patients[:total],
                                  "role": ["val"] * syn.offset + ["test"] * syn.n,
                                  "view": np.where(np.arange(total) % 3 == 0, "AP", "PA"),
                                  **{k: v.astype(int) for k, v in syn.labels.items()}})
            index["no_finding"] = (index[list(syn.labels)].sum(axis=1) == 0).astype(int)
            index.to_csv(work / "tables" / "nih_eval_index.csv", index=False)
            pd.DataFrame({"image_id": ids, "dice_mean": 0.85}).to_csv(work / "tables" / "nih_dice.csv", index=False)
            base = predict_from_cache(np.load(cache / "nih_224_f16.npy"), window_model, PATHS, batch_size=32)
            pd.concat([index[["image_id", "role"]], base], axis=1).to_csv(
                work / "predictions" / "nih_fake_baseline.csv", index=False)
            run = load(ROOT / "scripts" / "step6_run_masking.py")
            code = run.main(["--weights", "fake", "--work-dir", str(work), "--cache-dir", str(cache),
                             "--placements", "2", "--alt-placements", "2", "--alt-images", "60",
                             "--shard-size", "64", "--batch-size", "32", "--workers", "2", "--phase", "main"],
                            load_models_fn=lambda w, d: {"fake": (window_model, PATHS)})
            self.assertEqual(code, 0)
            # a fake Grad-CAM table so the decision rule can read it
            pd.DataFrame({"model": "fake", "finding": "cardiomegaly", "label": 1,
                          "E_outside": [0.4, 0.5, 0.6]}).to_csv(work / "results" / "gradcam_per_image.csv", index=False)
            st = load(ROOT / "scripts" / "step8_statistics.py")
            self.assertEqual(st.main(["--weights", "fake", "--work-dir", str(work)]), 0)
            res = pd.read_csv(work / "results" / "stats_paired_tests.csv")
            dec = pd.read_csv(work / "results" / "stats_decision_rule.csv")

            def get(finding, cond, subset="all"):
                return res[(res.finding == finding) & (res.condition == cond) & (res.subset == subset)].iloc[0]

            # hiding the region that holds the signal is a large, highly significant change
            for finding in FINDINGS:
                r = get(finding, "target_masked")
                self.assertGreater(r.delta_auroc, 0.3)
                self.assertLess(r.p_auc_holm, 0.001)
                self.assertLess(r.p_dp_holm, 0.001)
                self.assertEqual(r.family, "B")
            # hiding an unrelated region leaves this fake model untouched
            self.assertAlmostEqual(get("cardiomegaly", "border").delta_auroc, 0.0, places=6)
            self.assertAlmostEqual(get("cardiomegaly", "nonanatomical").median_dp_abs, 0.0, places=6)
            # exact zeros are floored at 1e-300 and never reported as 0
            for col in ("p_dp_holm", "p_auc_holm", "p_dp_raw", "p_auc_raw"):
                self.assertTrue((res[col].dropna() >= 1e-300).all(), col)
            # a model with no shortcut is never flagged
            self.assertEqual(len(dec), len(FINDINGS) * 4)
            self.assertFalse(dec.flagged.any())
            # Holm families: 9 B tests and 12 D tests, adjusted p never below raw p
            main = res[(res.subset == "all") & res.family.isin(["B", "D"])]
            self.assertEqual((main.family == "B").sum(), 3 * len(FINDINGS))
            self.assertEqual((main.family == "D").sum(), 4 * len(FINDINGS))
            self.assertTrue((main.p_dp_holm.dropna() >= main.p_dp_raw.dropna() - 1e-12).all())
            # cardiomegaly PA-only rows exist and sit outside the Holm families
            pa = res[res.subset == "PA"]
            self.assertTrue(len(pa) > 0 and pa.p_dp_holm.isna().all())
            # secondary family: hiding the target beats hiding a random area of the same size
            sec = res[(res.family == "S") & (res.subset == "all")]
            self.assertEqual(len(sec), len(FINDINGS))
            self.assertTrue((sec.mean_dp_abs > 0).all())


if __name__ == "__main__":
    unittest.main()
