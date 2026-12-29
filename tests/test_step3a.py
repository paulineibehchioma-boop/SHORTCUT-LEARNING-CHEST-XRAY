import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shortcut_cxr.cache import (  # noqa: E402
    build_cache, fill_value, open_cache, predict_from_cache, sample_validation_patients)
from shortcut_cxr.models_xrv import SCORE_COLUMNS, prepare_image  # noqa: E402

PATHS = ["Consolidation", "Effusion", "Pneumonia", "Cardiomegaly", "Atelectasis", "Pneumothorax", "Nodule", "Mass"]
SIZE = 8
IDENTITY = lambda x: x  # noqa: E731


def make_images(tmp, n=5):
    paths = []
    for i in range(n):
        p = Path(tmp) / f"i{i}.png"
        Image.fromarray(np.full((SIZE, SIZE), 20 + 40 * i, dtype=np.uint8)).save(p)
        paths.append(str(p))
    return paths


def fake_predict(batch):
    level = batch.reshape(len(batch), -1).mean(axis=1)
    out = np.zeros((len(batch), len(PATHS)))
    out[:, 3] = 1 / (1 + np.exp(-level / 400))
    return out


class CacheTests(unittest.TestCase):
    def test_cache_matches_direct_preparation(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = make_images(tmp)
            f = Path(tmp) / "c.npy"
            build_cache(paths, f, transform=IDENTITY, size=SIZE, workers=2, chunk=2)
            cache = open_cache(f)
            self.assertEqual(cache.shape, (5, SIZE, SIZE))
            direct = prepare_image(np.full((SIZE, SIZE), 100.0, dtype=np.float32), transform=IDENTITY)[0]
            np.testing.assert_allclose(cache[2], direct, atol=1.0)

    def test_predictions_follow_cache_order_and_have_four_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "c.npy"
            build_cache(make_images(tmp), f, transform=IDENTITY, size=SIZE, chunk=2)
            preds = predict_from_cache(open_cache(f), fake_predict, PATHS, batch_size=2)
        self.assertEqual(len(preds), 5)
        self.assertFalse(preds[SCORE_COLUMNS].isna().any().any())
        self.assertTrue(preds.cardiomegaly.is_monotonic_increasing)

    def test_mask_is_applied_per_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "c.npy"
            build_cache(make_images(tmp), f, transform=IDENTITY, size=SIZE, chunk=2)
            seen = []

            def predict(batch):
                seen.append(batch.copy())
                return np.zeros((len(batch), len(PATHS)))

            def mask_fn(start, stop):
                m = np.zeros((stop - start, SIZE, SIZE), dtype=bool)
                m[:, :4] = True
                return m

            predict_from_cache(open_cache(f), predict, PATHS, mask_fn=mask_fn, batch_size=2)
        batch = np.concatenate(seen)
        self.assertTrue((batch[:, 0, :4] == fill_value(0.0)).all())
        self.assertTrue((batch[:, 0, 4:] > -1024).all())

    def test_wrong_mask_shape_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "c.npy"
            build_cache(make_images(tmp, 3), f, transform=IDENTITY, size=SIZE)
            with self.assertRaises(ValueError):
                predict_from_cache(open_cache(f), fake_predict, PATHS,
                                   mask_fn=lambda a, b: np.zeros((1, SIZE, SIZE), dtype=bool))


class ValidationSampleTests(unittest.TestCase):
    def test_patients_are_never_split_and_size_is_reached(self):
        rows = [{"patient_id": p, "image_id": f"{p}_{k}"} for p in range(40) for k in range(p % 4 + 1)]
        tv = pd.DataFrame(rows)
        val = sample_validation_patients(tv, 30, seed=1)
        self.assertGreaterEqual(len(val), 30)
        for p in val.patient_id.unique():
            self.assertEqual(len(val[val.patient_id == p]), len(tv[tv.patient_id == p]))

    def test_sample_is_reproducible(self):
        tv = pd.DataFrame([{"patient_id": p, "image_id": f"{p}_{k}"} for p in range(40) for k in range(2)])
        a = sample_validation_patients(tv, 20, seed=5).image_id.tolist()
        b = sample_validation_patients(tv, 20, seed=5).image_id.tolist()
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
