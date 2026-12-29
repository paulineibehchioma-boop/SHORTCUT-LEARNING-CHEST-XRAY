import sys
import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shortcut_cxr.metrics import (  # noqa: E402
    auc_bootstrap, auc_weighted, brier, ece, patient_weights, rates_bootstrap, youden_threshold)


class AucTests(unittest.TestCase):
    def test_matches_sklearn_on_random_data(self):
        rng = np.random.default_rng(0)
        y = rng.random(500) > 0.7
        s = rng.random(500) + 0.4 * y
        self.assertAlmostEqual(auc_weighted(y, s), roc_auc_score(y, s), places=10)

    def test_ties_count_half(self):
        self.assertAlmostEqual(auc_weighted([1, 0, 1, 0], [0.5, 0.5, 0.5, 0.5]), 0.5)

    def test_perfect_and_reversed(self):
        self.assertEqual(auc_weighted([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertEqual(auc_weighted([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]), 0.0)

    def test_weights_equal_duplicating_rows(self):
        y = np.array([0, 1, 0, 1, 1])
        s = np.array([0.2, 0.7, 0.6, 0.4, 0.9])
        w = np.array([1, 2, 1, 3, 1])
        dup = np.repeat(np.arange(5), w)
        self.assertAlmostEqual(auc_weighted(y, s, w), auc_weighted(y[dup], s[dup]), places=10)

    def test_single_class_is_nan(self):
        self.assertTrue(np.isnan(auc_weighted([1, 1, 1], [0.1, 0.2, 0.3])))


class BootstrapTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.patients = np.repeat(np.arange(200), 3)
        self.y = rng.random(600) > 0.8
        self.s = rng.random(600) + 0.5 * self.y

    def test_weights_resample_whole_patients(self):
        W = patient_weights(self.patients, 20, seed=0)
        self.assertEqual(W.shape, (20, 600))
        for row in W:  # the three images of a patient always share one weight
            self.assertTrue((row.reshape(200, 3) == row.reshape(200, 3)[:, :1]).all())
            self.assertEqual(row.sum(), 600)

    def test_interval_contains_point_estimate(self):
        W = patient_weights(self.patients, 200, seed=0)
        point, lo, hi = auc_bootstrap(self.y, self.s, W)
        self.assertLess(lo, point)
        self.assertGreater(hi, point)

    def test_reproducible(self):
        a = patient_weights(self.patients, 5, seed=3)
        b = patient_weights(self.patients, 5, seed=3)
        self.assertTrue((a == b).all())

    def test_rates_at_threshold(self):
        y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
        s = np.array([0.9, 0.8, 0.7, 0.2, 0.6, 0.3, 0.2, 0.1])
        W = patient_weights(np.arange(8), 50, seed=0)
        (sens, _, _), (spec, _, _) = rates_bootstrap(y, s, 0.5, W)
        self.assertAlmostEqual(sens, 0.75)
        self.assertAlmostEqual(spec, 0.75)


class ThresholdAndCalibrationTests(unittest.TestCase):
    def test_youden_separates_clean_classes(self):
        y = [0, 0, 0, 1, 1, 1]
        s = [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]
        t = youden_threshold(y, s)
        self.assertTrue(0.3 < t <= 0.7)

    def test_ece_of_a_constant_overconfident_score(self):
        y = np.array([1, 0] * 50)
        self.assertAlmostEqual(ece(y, np.full(100, 0.9)), 0.4, places=6)

    def test_ece_of_perfectly_calibrated_scores_is_zero(self):
        y = np.array([1] * 5 + [0] * 5)
        self.assertAlmostEqual(ece(y, np.full(10, 0.5)), 0.0, places=6)

    def test_brier(self):
        self.assertAlmostEqual(brier([1, 0], [1.0, 0.0]), 0.0)
        self.assertAlmostEqual(brier([1, 0], [0.0, 1.0]), 1.0)


if __name__ == "__main__":
    unittest.main()
