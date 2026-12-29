import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shortcut_cxr.conditions import (  # noqa: E402
    GRID, ConditionMasks, border_mask, build_region_cache, corner_mask, ok_path, pack_regions,
    random_area_matched, unpack_regions)
from shortcut_cxr.regions import build_regions  # noqa: E402


def encode_rle(mask):
    flat = np.asarray(mask, dtype=np.uint8).ravel()
    padded = np.concatenate([[0], flat, [0]])
    changes = np.nonzero(padded[1:] != padded[:-1])[0]
    return " ".join(f"{s + 1} {e - s}" for s, e in zip(changes[0::2], changes[1::2]))


def chest(size=GRID):
    left, right, heart = (np.zeros((size, size), dtype=bool) for _ in range(3))
    left[50:170, 25:95] = True
    right[50:170, 130:200] = True
    yy, xx = np.mgrid[:size, :size]
    heart[(yy - 125) ** 2 + (xx - 112) ** 2 <= 30 ** 2] = True
    return left, right, heart


class GeometryTests(unittest.TestCase):
    def test_border_frame_is_ten_percent(self):
        m = border_mask(0.10)
        self.assertTrue(m[0, 100] and m[21, 100] and not m[22, 100])
        self.assertFalse(m[100, 100])

    def test_corners_are_twenty_percent_squares(self):
        m = corner_mask(0.20)
        self.assertTrue(m[0, 0] and m[44, 44] and not m[45, 45] and m[-1, -1] and not m[112, 112])
        self.assertEqual(int(m.sum()), 4 * 45 * 45)


class RandomControlTests(unittest.TestCase):
    def test_area_matches_and_is_reproducible(self):
        target = chest()[0]
        a = random_area_matched(target, np.random.default_rng([1, 2, 3]))
        b = random_area_matched(target, np.random.default_rng([1, 2, 3]))
        self.assertTrue((a == b).all())
        self.assertLessEqual(abs(int(a.sum()) - int(target.sum())), 0.05 * target.sum())

    def test_different_seeds_give_different_masks(self):
        target = chest()[0]
        a = random_area_matched(target, np.random.default_rng([1, 2, 3]))
        b = random_area_matched(target, np.random.default_rng([1, 9, 3]))
        self.assertFalse((a == b).all())

    def test_empty_target_gives_empty_mask(self):
        self.assertFalse(random_area_matched(np.zeros((GRID, GRID), dtype=bool), np.random.default_rng(0)).any())


class CacheAndConditionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        tmp = Path(self.tmp.name)
        left, right, heart = chest()
        self.regions = build_regions(left, right, heart)
        entries = pd.DataFrame([{"position": p, "rle_left": encode_rle(left), "rle_right": encode_rle(right),
                                 "rle_heart": encode_rle(heart), "h": GRID, "w": GRID} for p in (0, 2)])
        self.file = tmp / "regions.npy"
        build_region_cache(entries, 3, self.file, workers=2)
        self.regcache = np.load(self.file, mmap_mode="r")
        images = np.zeros((3, GRID, GRID), dtype=np.float16)
        images[:, :] = -300.0
        images[0, 5, 5] = 1000.0        # bright spot outside the thorax (marker)
        images[0, 120, 60] = 1000.0     # bright spot inside the lung (must NOT be masked)
        self.images = images
        self.cond = ConditionMasks(self.regcache, self.images, seed=7)

    def tearDown(self):
        self.tmp.cleanup()

    def test_pack_unpack_round_trip(self):
        back = unpack_regions(pack_regions(self.regions))
        for name in ("lung", "cardiac", "pleural", "thoracic"):
            self.assertTrue((back[name] == self.regions[name]).all())

    def test_ok_flags(self):
        self.assertEqual(np.load(ok_path(self.file)).tolist(), [True, False, True])

    def test_target_and_complement(self):
        m = self.cond.batch("target_masked", "pneumonia_consolidation", 0, 1)[0]
        only = self.cond.batch("target_only", "pneumonia_consolidation", 0, 1)[0]
        self.assertTrue((m == self.regions["lung"]).all())
        self.assertTrue((only == ~m).all())

    def test_cross_regions(self):
        heart = self.cond.batch("cross_masked", "pleural_effusion", 0, 1)[0]
        lungs = self.cond.batch("cross_masked", "cardiomegaly", 0, 1)[0]
        self.assertTrue((heart == self.regions["cardiac"]).all())
        self.assertTrue((lungs == self.regions["lung"]).all())

    def test_border_and_corners_never_touch_the_thorax(self):
        for c in ("border", "corners", "marker_text"):
            m = self.cond.batch(c, None, 0, 1)[0]
            self.assertFalse((m & self.regions["thoracic"]).any(), c)
        self.assertTrue(self.cond.batch("border", None, 0, 1)[0][0, 100])   # frame outside the thorax is hidden

    def test_nonanatomical_is_outside_the_thorax(self):
        m = self.cond.batch("nonanatomical", None, 0, 1)[0]
        self.assertFalse((m & self.regions["thoracic"]).any())

    def test_marker_condition_hits_outside_spot_but_not_the_lung_spot(self):
        m = self.cond.batch("marker_text", None, 0, 1)[0]
        self.assertTrue(m[5, 5])
        self.assertFalse(m[120, 60])

    def test_batch_shapes_and_random_control(self):
        m = self.cond.batch("random_area_matched", "cardiomegaly", 0, 3)
        self.assertEqual(m.shape, (3, GRID, GRID))
        self.assertEqual(self.cond.batch("border", None, 0, 3).shape, (3, GRID, GRID))

    def test_finding_conditions_need_a_finding(self):
        with self.assertRaises(ValueError):
            self.cond.batch("target_masked", None, 0, 1)
        with self.assertRaises(ValueError):
            self.cond.batch("nonsense", "cardiomegaly", 0, 1)


if __name__ == "__main__":
    unittest.main()
