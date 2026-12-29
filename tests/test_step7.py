import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shortcut_cxr.attribution import (  # noqa: E402
    GRID, attribution_metrics, bilinear_reference, summarise_attribution)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAVE_TORCH = True
except ImportError:                                      # the numpy tests still run without torch
    HAVE_TORCH = False


def box(r0, r1, c0, c1):
    m = np.zeros((1, GRID, GRID), dtype=bool)
    m[0, r0:r1, c0:c1] = True
    return m


class KnownHotRegionTests(unittest.TestCase):
    """A synthetic map with a known hot region must give the numbers worked out by hand."""

    def setUp(self):
        self.target = box(56, 168, 56, 168)               # 112 x 112 = 25% of the image
        self.nonanat = ~box(40, 184, 40, 184)             # everything outside a 144 x 144 block

    def cam(self, region=None, value=1.0):
        c = np.zeros((1, GRID, GRID))
        if region is None:
            c += value
        else:
            c[region] = value
        return c

    def test_everything_hot_inside_the_target(self):
        r = attribution_metrics(self.cam(self.target), self.target, self.nonanat)
        self.assertAlmostEqual(float(r["A_inside"][0]), 100.0)
        self.assertAlmostEqual(float(r["A_outside"][0]), 0.0)
        self.assertAlmostEqual(float(r["E_target"][0]), 4.0)      # 100% of the mass in 25% of the area
        self.assertAlmostEqual(float(r["E_outside"][0]), 0.0)

    def test_uniform_map_has_enrichment_one_everywhere(self):
        r = attribution_metrics(self.cam(None, 0.7), self.target, self.nonanat)
        self.assertAlmostEqual(float(r["A_inside"][0]), 25.0)
        self.assertAlmostEqual(float(r["E_target"][0]), 1.0)
        self.assertAlmostEqual(float(r["E_outside"][0]), 1.0)
        self.assertAlmostEqual(float(r["A_outside"][0]), 100 * float(r["nonanat_area"][0]))

    def test_everything_hot_outside_the_thorax(self):
        r = attribution_metrics(self.cam(self.nonanat), self.target, self.nonanat)
        self.assertAlmostEqual(float(r["A_outside"][0]), 100.0)
        self.assertAlmostEqual(float(r["E_outside"][0]), 1.0 / float(r["nonanat_area"][0]))
        self.assertAlmostEqual(float(r["A_inside"][0]), 0.0)

    def test_half_the_mass_inside(self):
        cam = self.cam(self.target, 1.0)
        outside_one = np.zeros_like(cam, dtype=bool)
        outside_one[0, 0:112, 0:112] = True               # 112 x 112 area with the same total mass, outside
        cam = np.where(outside_one & ~self.target, 1.0, cam)
        r = attribution_metrics(cam, self.target, self.nonanat)
        mass_in = float(cam[self.target].sum())
        self.assertAlmostEqual(float(r["A_inside"][0]), 100 * mass_in / cam.sum())

    def test_scaling_the_map_changes_nothing(self):
        cam = np.random.default_rng(0).random((1, GRID, GRID))
        a = attribution_metrics(cam, self.target, self.nonanat)
        b = attribution_metrics(cam * 37.0, self.target, self.nonanat)
        for k in ("A_inside", "A_outside", "E_target", "E_outside"):
            self.assertAlmostEqual(float(a[k][0]), float(b[k][0]), places=9)

    def test_zero_map_and_empty_region_give_nan(self):
        r = attribution_metrics(np.zeros((1, GRID, GRID)), self.target, self.nonanat)
        self.assertTrue(bool(r["cam_zero"][0]) and np.isnan(r["A_inside"][0]) and np.isnan(r["E_target"][0]))
        empty = np.zeros_like(self.target)
        r2 = attribution_metrics(self.cam(None), empty, self.nonanat)
        self.assertTrue(np.isnan(r2["E_target"][0]))

    def test_batch_of_images(self):
        cam = np.concatenate([self.cam(self.target), self.cam(self.nonanat)])
        tgt = np.concatenate([self.target, self.target])
        non = np.concatenate([self.nonanat, self.nonanat])
        r = attribution_metrics(cam, tgt, non)
        self.assertEqual(r["A_inside"].shape, (2,))
        self.assertAlmostEqual(float(r["A_inside"][0]), 100.0)
        self.assertAlmostEqual(float(r["A_inside"][1]), 0.0)

    def test_negative_values_are_clipped(self):
        cam = self.cam(self.target) - 0.5
        r = attribution_metrics(cam, self.target, self.nonanat)
        self.assertAlmostEqual(float(r["A_inside"][0]), 100.0)


class UpsamplingReferenceTests(unittest.TestCase):
    def test_mass_is_preserved_and_range_kept(self):
        c = np.random.default_rng(1).random((7, 7))
        u = bilinear_reference(c)
        self.assertEqual(u.shape, (GRID, GRID))
        self.assertGreaterEqual(u.min(), c.min() - 1e-12)
        self.assertLessEqual(u.max(), c.max() + 1e-12)
        self.assertAlmostEqual(u.mean(), c.mean(), places=2)

    def test_constant_map_stays_constant(self):
        self.assertTrue(np.allclose(bilinear_reference(np.full((7, 7), 0.3)), 0.3))


class SummaryTests(unittest.TestCase):
    def test_summary_table(self):
        rng = np.random.default_rng(0)
        n = 400
        df = pd.DataFrame({"model": "m", "finding": "cardiomegaly", "patient_id": np.repeat(np.arange(n // 2), 2),
                           "label": (rng.random(n) < 0.3).astype(int), "cam_zero": False,
                           "target_area": 0.1, "nonanat_area": 0.4,
                           "A_inside": rng.uniform(20, 60, n), "E_target": rng.uniform(0.5, 4, n),
                           "A_outside": rng.uniform(5, 20, n), "E_outside": rng.uniform(0.1, 0.9, n)})
        s = summarise_attribution(df, boot=50, seed=1)
        self.assertEqual(set(s["sample"]), {"positives", "negatives", "all"})
        row = s[s["sample"] == "all"].iloc[0]
        self.assertEqual(int(row["n_images"]), n)
        self.assertAlmostEqual(row["A_inside_mean"], df["A_inside"].mean(), places=6)
        self.assertLess(row["A_inside_mean_lo"], row["A_inside_mean"])
        self.assertGreater(row["A_inside_mean_hi"], row["A_inside_mean"])
        self.assertAlmostEqual(row["share_E_outside_gt1"], 0.0)
        self.assertAlmostEqual(row["E_target_median"], df["E_target"].median(), places=9)

    def test_zero_maps_are_left_out_and_counted(self):
        df = pd.DataFrame({"model": "m", "finding": "f", "patient_id": [1, 2, 3, 4], "label": [1, 1, 1, 1],
                           "cam_zero": [False, False, False, True], "target_area": 0.1, "nonanat_area": 0.4,
                           "A_inside": [10, 20, 30, np.nan], "E_target": [1, 2, 3, np.nan],
                           "A_outside": [1, 2, 3, np.nan], "E_outside": [.1, .2, .3, np.nan]})
        s = summarise_attribution(df, boot=20, seed=0)
        row = s[s["sample"] == "positives"].iloc[0]
        self.assertEqual(int(row["n_images"]), 3)
        self.assertEqual(int(row["n_cam_zero"]), 1)


@unittest.skipUnless(HAVE_TORCH, "torch is not installed here; this runs on Kaggle")
class TorchGradCamTests(unittest.TestCase):
    """A tiny DenseNet-shaped model (features -> ReLU -> pool -> classifier) with a known answer."""

    @classmethod
    def make_model(cls):
        class Toy(nn.Module):
            def __init__(self):
                super().__init__()
                self.features = nn.Conv2d(1, 2, kernel_size=32, stride=32, bias=False)   # 224 -> 7 x 7
                self.classifier = nn.Linear(2, 3)
                with torch.no_grad():
                    self.features.weight.zero_()
                    self.features.weight[0].fill_(1.0 / 1024.0)       # channel 0 = mean intensity of each cell
                    self.classifier.weight.copy_(torch.tensor([[1.0, 0.0], [2.0, 0.0], [0.0, 1.0]]))
                    self.classifier.bias.zero_()

            def forward(self, x):
                f = F.relu(self.features(x))
                return self.classifier(F.adaptive_avg_pool2d(f, 1).flatten(1))
        return Toy().eval()

    def setUp(self):
        self.model = self.make_model()
        x = np.zeros((1, 1, GRID, GRID), dtype=np.float32)
        x[0, 0, 64:128, 64:128] = 1.0                           # the hot square: cells (2..3, 2..3)
        self.x = torch.from_numpy(x)
        self.region = box(64, 128, 64, 128)

    def test_forward_split_matches_the_model(self):
        from shortcut_cxr.attribution import check_forward_matches
        self.assertLess(check_forward_matches(self.model, self.x), 1e-6)

    def test_mismatch_is_detected(self):
        from shortcut_cxr.attribution import check_forward_matches
        class Wrong(nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner, self.features, self.classifier = inner, inner.features, inner.classifier
            def forward(self, x):
                return self.inner(x) * 2.0
        with self.assertRaises(RuntimeError):
            check_forward_matches(Wrong(self.model), self.x)

    def test_cam_matches_the_numpy_reference(self):
        from shortcut_cxr.attribution import cam_from_parts, forward_parts
        a, logits = forward_parts(self.model, self.x)
        cam = cam_from_parts(a, logits, torch.tensor([0])).numpy()[0]
        small = np.zeros((7, 7))
        small[2:4, 2:4] = 1.0
        ref = bilinear_reference(small)
        ref = ref / ref.max()
        self.assertTrue(np.allclose(cam, ref, atol=1e-5))
        self.assertAlmostEqual(float(cam.max()), 1.0, places=6)

    def test_known_hot_region_gives_the_expected_numbers(self):
        from shortcut_cxr.attribution import cam_from_parts, forward_parts
        a, logits = forward_parts(self.model, self.x)
        cam = cam_from_parts(a, logits, torch.tensor([0])).numpy()
        got = attribution_metrics(cam, self.region, ~self.region)
        small = np.zeros((7, 7))
        small[2:4, 2:4] = 1.0
        ref = bilinear_reference(small)[None]
        want = attribution_metrics(ref, self.region, ~self.region)
        for k in ("A_inside", "A_outside", "E_target", "E_outside"):
            self.assertAlmostEqual(float(got[k][0]), float(want[k][0]), places=3)
        self.assertGreater(float(got["E_target"][0]), 5.0)    # the 8% region holds most of the map

    def test_each_image_can_use_its_own_output_unit(self):
        from shortcut_cxr.attribution import cam_from_parts, forward_parts
        x2 = torch.cat([self.x, self.x])
        a, logits = forward_parts(self.model, x2)
        cam = cam_from_parts(a, logits, torch.tensor([0, 1])).numpy()
        self.assertTrue(np.allclose(cam[0], cam[1], atol=1e-6))      # units 0 and 1 weight the same channel

    def test_a_unit_that_ignores_the_hot_channel_gives_a_zero_map(self):
        from shortcut_cxr.attribution import cam_from_parts, forward_parts
        a, logits = forward_parts(self.model, self.x)
        cam = cam_from_parts(a, logits, torch.tensor([2])).numpy()
        self.assertEqual(float(cam.max()), 0.0)
        self.assertTrue(bool(attribution_metrics(cam, self.region, ~self.region)["cam_zero"][0]))


if __name__ == "__main__":
    unittest.main()
