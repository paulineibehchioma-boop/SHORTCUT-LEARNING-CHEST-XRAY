import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shortcut_cxr.models_xrv import (  # noqa: E402
    SCORE_COLUMNS, apply_mask, normalize, predict_table, prepare_image,
    raw_from_outputs, scores_from_raw)

PATHS = ["Atelectasis", "Consolidation", "", "Pneumothorax", "Edema", "", "", "Effusion",
         "Pneumonia", "", "Cardiomegaly", "", "", "", "Lung Lesion", "Fracture",
         "Lung Opacity", "Enlarged Cardiomediastinum", "Nodule", "Mass"]


def fake_outputs(**named):
    out = np.zeros((1, len(PATHS)))
    for name, value in named.items():
        out[0, PATHS.index(name)] = value
    return out


class ScoreRuleTests(unittest.TestCase):
    def scores(self, **named):
        raw = raw_from_outputs(fake_outputs(**named), PATHS)
        return scores_from_raw(raw).iloc[0]

    def test_picks_outputs_by_name_despite_blank_names(self):
        raw = raw_from_outputs(fake_outputs(Pneumonia=0.3, Cardiomegaly=0.8), PATHS)
        self.assertAlmostEqual(raw.p_pneumonia[0], 0.3)
        self.assertAlmostEqual(raw.p_cardiomegaly[0], 0.8)

    def test_pneumonia_consolidation_is_the_higher_of_the_two(self):
        self.assertAlmostEqual(self.scores(Pneumonia=0.2, Consolidation=0.7).pneumonia_consolidation, 0.7)
        self.assertAlmostEqual(self.scores(Pneumonia=0.9, Consolidation=0.1).pneumonia_consolidation, 0.9)

    def test_no_finding_is_one_minus_highest_target(self):
        s = self.scores(Pneumonia=0.2, Consolidation=0.1, Cardiomegaly=0.6, Effusion=0.3)
        self.assertAlmostEqual(s.no_finding, 0.4)

    def test_no_finding_is_high_when_all_targets_low(self):
        s = self.scores(Pneumonia=0.01, Consolidation=0.02, Cardiomegaly=0.03, Effusion=0.04)
        self.assertAlmostEqual(s.no_finding, 0.96)

    def test_missing_output_raises(self):
        with self.assertRaises(KeyError):
            raw_from_outputs(np.zeros((1, 3)), ["A", "B", "C"])


class ImagePrepTests(unittest.TestCase):
    def test_normalize_endpoints_match_the_library_range(self):
        img = np.array([[0.0, 255.0]], dtype=np.float32)
        out = normalize(img)
        self.assertEqual((out.min(), out.max()), (-1024.0, 1024.0))

    def test_normalize_rejects_values_above_bound(self):
        with self.assertRaises(ValueError):
            normalize(np.array([[300.0]]))

    def test_apply_mask_changes_only_masked_pixels(self):
        img = np.full((4, 4), 200.0, dtype=np.float32)
        mask = np.zeros((4, 4), dtype=bool)
        mask[1:3, 1:3] = True
        out = apply_mask(img, mask, fill=0.0)
        self.assertEqual(int((out == 0).sum()), 4)
        self.assertEqual(int((out == 200).sum()), 12)
        self.assertTrue((img == 200).all())  # original untouched

    def test_apply_mask_shape_mismatch_raises(self):
        with self.assertRaises(ValueError):
            apply_mask(np.zeros((4, 4)), np.zeros((3, 3), dtype=bool))

    def test_prepare_image_uses_transform_and_keeps_float32(self):
        img = np.full((6, 8), 100.0, dtype=np.float32)
        out = prepare_image(img, transform=lambda x: x[:, :4, :4])
        self.assertEqual(out.shape, (1, 4, 4))
        self.assertEqual(out.dtype, np.float32)

    def test_mask_is_applied_on_the_model_grid_after_resizing(self):
        img = np.full((8, 8), 255.0, dtype=np.float32)
        shrink = lambda x: x[:, ::2, ::2]  # stands in for crop + resize: 8x8 -> 4x4
        mask = np.zeros((4, 4), dtype=bool)
        mask[:2] = True
        out = prepare_image(img, mask=mask, fill=0.0, transform=shrink)
        self.assertTrue((out[0, :2] == -1024.0).all())
        self.assertTrue((out[0, 2:] == 1024.0).all())

    def test_mask_on_the_wrong_grid_raises(self):
        with self.assertRaises(ValueError):
            prepare_image(np.full((8, 8), 255.0, dtype=np.float32),
                          mask=np.zeros((8, 8), dtype=bool), transform=lambda x: x[:, ::2, ::2])


class PredictTableTests(unittest.TestCase):
    def test_every_image_gets_four_scores_in_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = []
            for i in range(5):
                p = Path(tmp) / f"img{i}.png"
                Image.fromarray(np.full((16, 20), 50 + i * 10, dtype=np.uint8)).save(p)
                rows.append({"image_id": f"img{i}.png", "image_path": str(p)})
            df = pd.DataFrame(rows)

            def predict_fn(batch):  # fake model: score depends on mean intensity of each image
                level = batch.reshape(len(batch), -1).mean(axis=1)
                out = np.zeros((len(batch), len(PATHS)))
                out[:, PATHS.index("Cardiomegaly")] = 1 / (1 + np.exp(-level / 300))
                return out

            result, seconds = predict_table(df, predict_fn, PATHS, transform=lambda x: x, batch_size=2, workers=2)
        self.assertEqual(result.image_id.tolist(), df.image_id.tolist())
        self.assertEqual(len(result), 5)
        self.assertFalse(result[SCORE_COLUMNS].isna().any().any())
        self.assertTrue(result.cardiomegaly.is_monotonic_increasing)

    def test_mask_function_is_applied(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "a.png"
            Image.fromarray(np.full((8, 8), 255, dtype=np.uint8)).save(p)
            df = pd.DataFrame({"image_id": ["a.png"], "image_path": [str(p)]})
            seen = {}

            def predict_fn(batch):
                seen["min"] = batch.min()
                return np.zeros((len(batch), len(PATHS)))

            predict_table(df, predict_fn, PATHS, transform=lambda x: x,
                          mask_fn=lambda image_id: np.ones((8, 8), dtype=bool))
        self.assertEqual(seen["min"], -1024.0)


if __name__ == "__main__":
    unittest.main()
