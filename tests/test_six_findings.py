"""Checks specific to the six-finding study (they are skipped when SHORTCUT_FINDINGS=three)."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shortcut_cxr import findings as fd  # noqa: E402
from shortcut_cxr.labels_nih import derive_targets as nih_targets  # noqa: E402
from shortcut_cxr.models_xrv import RAW_COLUMNS, SCORE_COLUMNS, scores_from_raw  # noqa: E402
from shortcut_cxr.regions import CROSS_REGION, TARGET_REGION  # noqa: E402

SIX = fd.MODE != "three"


@unittest.skipUnless(SIX, "six-finding mode only")
class FindingListTests(unittest.TestCase):
    def test_the_list(self):
        self.assertEqual(fd.FINDINGS, ["pneumonia_consolidation", "cardiomegaly", "pleural_effusion",
                                       "atelectasis", "pneumothorax", "nodule_mass"])
        self.assertEqual(fd.TARGETS, fd.FINDINGS + ["no_finding"])
        self.assertEqual(SCORE_COLUMNS, fd.TARGETS)

    def test_every_finding_has_a_target_and_a_different_cross_region(self):
        for f in fd.FINDINGS:
            self.assertIn(TARGET_REGION[f], {"lung", "cardiac", "pleural"})
            self.assertIn(CROSS_REGION[f], {"lung", "cardiac", "pleural"})
            self.assertNotEqual(TARGET_REGION[f], CROSS_REGION[f])

    def test_raw_outputs_are_unique_and_cover_every_finding(self):
        self.assertEqual(len(RAW_COLUMNS), len(set(RAW_COLUMNS)))
        for f in fd.FINDINGS:
            for n in fd.SPEC[f]["raw"]:
                self.assertIn(fd.raw_column(n), RAW_COLUMNS)

    def test_limited_findings_are_the_two_rare_ones(self):
        self.assertEqual(fd.LIMITED, ["atelectasis", "pneumothorax"])


@unittest.skipUnless(SIX, "six-finding mode only")
class ScoreTests(unittest.TestCase):
    def raw(self, **kw):
        d = {c: [0.01] for c in RAW_COLUMNS}
        for k, v in kw.items():
            d["p_" + k] = [v]
        return pd.DataFrame(d)

    def test_nodule_mass_is_the_higher_of_the_two(self):
        s = scores_from_raw(self.raw(nodule=0.2, mass=0.7))
        self.assertAlmostEqual(float(s["nodule_mass"].iloc[0]), 0.7)
        s = scores_from_raw(self.raw(nodule=0.9, mass=0.1))
        self.assertAlmostEqual(float(s["nodule_mass"].iloc[0]), 0.9)

    def test_new_findings_read_their_own_output(self):
        s = scores_from_raw(self.raw(atelectasis=0.4, pneumothorax=0.6))
        self.assertAlmostEqual(float(s["atelectasis"].iloc[0]), 0.4)
        self.assertAlmostEqual(float(s["pneumothorax"].iloc[0]), 0.6)

    def test_no_finding_is_one_minus_the_highest_of_all_six(self):
        s = scores_from_raw(self.raw(pneumothorax=0.8))
        self.assertAlmostEqual(float(s["no_finding"].iloc[0]), 0.2)


@unittest.skipUnless(SIX, "six-finding mode only")
class NihLabelTests(unittest.TestCase):
    def test_nodule_or_mass_and_the_new_labels(self):
        rows = [("a.png", "Nodule"), ("b.png", "Mass"), ("c.png", "Atelectasis|Pneumothorax"),
                ("d.png", "No Finding"), ("e.png", "Infiltration")]
        t = nih_targets(pd.DataFrame({"image_id": [r[0] for r in rows], "nih_labels": [r[1] for r in rows],
                                      "patient_id": range(5), "age": 50, "view": "PA", "split": "train_val"}))
        self.assertEqual(list(t["nodule_mass"]), [1, 1, 0, 0, 0])
        self.assertEqual(list(t["atelectasis"]), [0, 0, 1, 0, 0])
        self.assertEqual(list(t["pneumothorax"]), [0, 0, 1, 0, 0])
        self.assertEqual(list(t["no_finding"]), [0, 0, 0, 1, 1])   # Infiltration is not a study finding, so it counts as none of them


import importlib.util  # noqa: E402


@unittest.skipUnless(SIX and importlib.util.find_spec("torch"), "needs six-finding mode and torch")
class GradcamUnitTests(unittest.TestCase):
    def test_unit_follows_the_higher_logit_for_nodule_mass_and_is_fixed_otherwise(self):
        import torch
        from shortcut_cxr.attribution import select_unit
        paths = ["Atelectasis", "Mass", "Nodule", "Effusion"]
        logits = torch.tensor([[0.0, 2.0, 1.0, 0.5], [0.0, 0.1, 3.0, 0.5]])
        unit, names = select_unit(logits, paths, "nodule_mass")
        self.assertEqual(unit.tolist(), [1, 2])
        self.assertEqual(list(names), ["Mass", "Nodule"])
        unit, names = select_unit(logits, paths, "pleural_effusion")
        self.assertEqual(unit.tolist(), [3, 3])
        self.assertEqual(set(names), {"Effusion"})


# The real output lists (from the recorded output-check tables of torchxrayvision 1.5.7); "" = an unused slot.
CHEX_LIKE = ["Atelectasis", "Consolidation", "", "Pneumothorax", "Edema", "", "", "Effusion", "Pneumonia", "",
             "Cardiomegaly", "", "", "", "Lung Lesion", "Fracture", "Lung Opacity", "Enlarged Cardiomediastinum"]
PC_LIKE = ["Atelectasis", "Consolidation", "Infiltration", "Pneumothorax", "Edema", "Emphysema", "Fibrosis", "Effusion",
           "Pneumonia", "Pleural_Thickening", "Cardiomegaly", "Nodule", "Mass", "Hernia", "", "Fracture", "", ""]


class RealOutputListTests(unittest.TestCase):
    def outputs(self, paths, seed=0):
        return np.random.default_rng(seed).uniform(0.01, 0.99, size=(7, len(paths)))

    def test_models_without_nodule_and_mass_use_lung_lesion(self):
        from shortcut_cxr.models_xrv import raw_from_outputs
        for paths in (CHEX_LIKE, PC_LIKE):
            out = self.outputs(paths)
            sc = scores_from_raw(raw_from_outputs(out, paths))        # must not raise
            self.assertTrue(np.isfinite(sc.to_numpy()).all())
            if "nodule_mass" in fd.FINDINGS:
                ix = lambda n: paths.index(n)  # noqa: E731
                want = (out[:, ix("Lung Lesion")] if paths is CHEX_LIKE
                        else np.maximum(out[:, ix("Nodule")], out[:, ix("Mass")]))
                np.testing.assert_allclose(sc["nodule_mass"].to_numpy(), want)

    def test_a_model_missing_a_required_output_still_stops(self):
        from shortcut_cxr.models_xrv import raw_from_outputs
        paths = [p for p in PC_LIKE if p != "Cardiomegaly"]
        with self.assertRaises(KeyError):
            raw_from_outputs(self.outputs(paths), paths)

    def test_a_model_with_none_of_the_nodule_outputs_stops(self):
        if "nodule_mass" not in fd.FINDINGS:
            self.skipTest("six-finding mode only")
        from shortcut_cxr.models_xrv import raw_from_outputs
        paths = [p for p in CHEX_LIKE if p != "Lung Lesion"]
        with self.assertRaises(KeyError):
            raw_from_outputs(self.outputs(paths), paths)


if __name__ == "__main__":
    unittest.main()
