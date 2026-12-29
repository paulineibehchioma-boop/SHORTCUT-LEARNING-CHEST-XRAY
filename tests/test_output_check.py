import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from check_model_outputs import output_auroc_matrix, verdict  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

PATHS = ["Atelectasis", "Cardiomegaly", "Consolidation", "Effusion", "Pneumonia", "Fibrosis", "Pneumothorax", "Nodule", "Mass"]


def make(seed=0, n=1500):
    rng = np.random.default_rng(seed)
    labels = pd.DataFrame({"pneumonia_consolidation": rng.random(n) < 0.15, "cardiomegaly": rng.random(n) < 0.2,
                           "pleural_effusion": rng.random(n) < 0.3}).astype(int)
    raw = rng.normal(0, 1, (n, len(PATHS)))
    raw[:, 1] += 1.5 * labels["cardiomegaly"]
    raw[:, 3] += 1.2 * labels["pleural_effusion"]
    raw[:, 4] += 0.8 * labels["pneumonia_consolidation"]
    raw[:, 2] += 0.8 * labels["pneumonia_consolidation"]
    return raw, labels


class OutputCheckTests(unittest.TestCase):
    def test_matrix_matches_sklearn(self):
        raw, labels = make()
        m = output_auroc_matrix(raw, PATHS, labels)
        self.assertEqual(m.shape, (len(PATHS), 3))
        for k, name in enumerate(PATHS):
            self.assertAlmostEqual(m.loc[name, "cardiomegaly"], roc_auc_score(labels["cardiomegaly"], raw[:, k]), places=10)

    def test_right_outputs_are_accepted(self):
        raw, labels = make()
        m = output_auroc_matrix(raw, PATHS, labels)
        for f in labels.columns:
            self.assertTrue(verdict(m, f).startswith("ok"), (f, verdict(m, f)))

    def test_a_swapped_output_is_caught(self):
        raw, labels = make()
        raw[:, [1, 5]] = raw[:, [5, 1]]                  # cardiomegaly signal now sits in the 'Fibrosis' column
        m = output_auroc_matrix(raw, PATHS, labels)
        v = verdict(m, "cardiomegaly")
        self.assertTrue(v.startswith("CHECK") and "Fibrosis" in v, v)

    def test_constant_or_nan_outputs_give_nan_not_errors(self):
        raw, labels = make()
        raw[:, 0] = 0.5
        raw[:5, 5] = np.nan
        m = output_auroc_matrix(raw, PATHS, labels)
        self.assertTrue(np.isnan(m.loc["Atelectasis"]).all() and np.isnan(m.loc["Fibrosis"]).all())


if __name__ == "__main__":
    unittest.main()
