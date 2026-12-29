import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shortcut_cxr.labels_nih import derive_targets, filter_adults, validate_table  # noqa: E402


def make(labels, age=40, view="PA", split="train_val", patient=1, image="a.png"):
    return {"image_id": image, "nih_labels": labels, "patient_id": patient,
            "age": age, "view": view, "split": split}


class LabelRuleTests(unittest.TestCase):
    def row(self, labels):
        return derive_targets(pd.DataFrame([make(labels)])).iloc[0]

    def test_pneumonia_alone_counts(self):
        r = self.row("Pneumonia")
        self.assertEqual((r.pneumonia_consolidation, r.no_finding), (1, 0))

    def test_consolidation_alone_counts(self):
        self.assertEqual(self.row("Consolidation").pneumonia_consolidation, 1)

    def test_both_counts_once(self):
        self.assertEqual(self.row("Pneumonia|Consolidation").pneumonia_consolidation, 1)

    def test_cardiomegaly_and_effusion(self):
        r = self.row("Cardiomegaly|Effusion")
        self.assertEqual((r.cardiomegaly, r.pleural_effusion, r.no_finding), (1, 1, 0))

    def test_strict_normal_is_no_finding(self):
        r = self.row("No Finding")
        self.assertEqual((r.no_finding, r.nih_strict_normal), (1, 1))

    def test_other_finding_is_our_no_finding_but_not_strict_normal(self):
        r = self.row("Infiltration")
        self.assertEqual((r.no_finding, r.nih_strict_normal), (1, 0))

    def test_unrelated_finding_does_not_trigger_targets(self):
        r = self.row("Atelectasis|Nodule")
        self.assertEqual((r.pneumonia_consolidation, r.cardiomegaly, r.pleural_effusion), (0, 0, 0))

    def test_adult_filter_boundaries(self):
        df = pd.DataFrame({"age": [17, 18, 100, 101, 414]})
        self.assertEqual(filter_adults(df)["age"].tolist(), [18, 100])


class ValidationTests(unittest.TestCase):
    def table(self, rows):
        return derive_targets(pd.DataFrame(rows))

    def test_clean_table_passes(self):
        t = self.table([make("No Finding", image="a.png", patient=1),
                        make("Effusion", image="b.png", patient=2, split="test")])
        self.assertEqual(validate_table(t), [])

    def test_patient_leak_is_caught(self):
        t = self.table([make("No Finding", image="a.png", patient=1),
                        make("Effusion", image="b.png", patient=1, split="test")])
        self.assertTrue(any("both train_val and test" in p for p in validate_table(t)))

    def test_duplicate_image_is_caught(self):
        t = self.table([make("No Finding", image="a.png", patient=1),
                        make("Effusion", image="a.png", patient=2)])
        self.assertTrue(any("duplicate" in p for p in validate_table(t)))

    def test_bad_age_is_caught(self):
        t = self.table([make("No Finding", age=414)])
        self.assertTrue(any("ages" in p for p in validate_table(t)))

    def test_bad_view_is_caught(self):
        t = self.table([make("No Finding", view="LL")])
        self.assertTrue(any("view" in p for p in validate_table(t)))

    def test_inconsistent_no_finding_is_caught(self):
        t = self.table([make("Effusion")])
        t.loc[0, "no_finding"] = 1
        self.assertTrue(any("inconsistent" in p for p in validate_table(t)))


if __name__ == "__main__":
    unittest.main()
