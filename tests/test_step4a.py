import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shortcut_cxr.regions import (  # noqa: E402
    CROSS_REGION, TARGET_REGION, build_regions, check_nesting, convex_hull_mask,
    decode_rle, grow, region_fractions, to_model_grid)


def encode_rle(mask):
    """Test helper: CheXmask-style RLE (1-based starts, row-major)."""
    flat = np.asarray(mask, dtype=np.uint8).ravel()
    padded = np.concatenate([[0], flat, [0]])
    changes = np.nonzero(padded[1:] != padded[:-1])[0]
    starts, ends = changes[0::2] + 1, changes[1::2] + 1
    return " ".join(f"{s} {e - s}" for s, e in zip(starts, ends))


def synthetic_masks(size=200):
    left, right, heart = (np.zeros((size, size), dtype=bool) for _ in range(3))
    left[40:160, 20:80] = True       # image-left lung
    right[40:160, 120:180] = True    # image-right lung
    yy, xx = np.mgrid[:size, :size]
    heart[(yy - 115) ** 2 + (xx - 100) ** 2 <= 30 ** 2] = True
    return left, right, heart


class DecodeTests(unittest.TestCase):
    def test_round_trip_random_mask(self):
        rng = np.random.default_rng(0)
        mask = rng.random((30, 40)) > 0.6
        self.assertTrue((decode_rle(encode_rle(mask), 30, 40) == mask).all())

    def test_starts_are_one_based(self):
        out = decode_rle("1 3", 2, 4)
        self.assertEqual(out.ravel().tolist(), [True, True, True, False, False, False, False, False])

    def test_row_major_order(self):
        out = decode_rle("5 2", 2, 4)   # pixels 5 and 6 => second row, first two columns
        self.assertTrue(out[1, 0] and out[1, 1] and not out[0].any())

    def test_run_touching_last_pixel(self):
        out = decode_rle("7 2", 2, 4)
        self.assertEqual(int(out.sum()), 2)
        self.assertTrue(out[1, 2] and out[1, 3])

    def test_adjacent_runs_are_merged(self):
        out = decode_rle("1 2 3 2", 1, 6)
        self.assertEqual(out.ravel().tolist(), [True] * 4 + [False] * 2)

    def test_invalid_rle_raises(self):
        with self.assertRaises(ValueError):
            decode_rle("1 2 3", 2, 4)
        with self.assertRaises(ValueError):
            decode_rle("7 5", 2, 4)

    def test_empty_rle_gives_empty_mask(self):
        self.assertFalse(decode_rle("", 4, 4).any())


class GeometryTests(unittest.TestCase):
    def test_grow_distance(self):
        mask = np.zeros((50, 50), dtype=bool)
        mask[25, 25] = True
        grown = grow(mask, 5)
        self.assertTrue(grown[25, 30] and not grown[25, 31])

    def test_hull_fills_the_gap_between_two_blocks(self):
        mask = np.zeros((60, 60), dtype=bool)
        mask[10:50, 5:20] = True
        mask[10:50, 40:55] = True
        hull = convex_hull_mask(mask)
        self.assertTrue(hull[30, 30])        # gap between the blocks
        self.assertFalse(hull[2, 2])         # far corner


class RegionTests(unittest.TestCase):
    def setUp(self):
        self.left, self.right, self.heart = synthetic_masks()
        self.regions = build_regions(self.left, self.right, self.heart, margin_frac=0.05, thoracic_frac=0.02)

    def test_lung_and_cardiac(self):
        self.assertTrue((self.regions["lung"] == (self.left | self.right)).all())
        self.assertTrue((self.regions["cardiac"] == self.heart).all())

    def test_pleural_margin_is_five_percent_of_width(self):
        pleural = self.regions["pleural"]      # 5% of 200 = 10 pixels
        self.assertTrue(pleural[100, 15])      # 5 px left of the left lung edge (col 20)
        self.assertTrue(pleural[100, 10])      # exactly 10 px away
        self.assertFalse(pleural[100, 5])      # 15 px away

    def test_pleural_excludes_the_gap_between_the_lungs(self):
        pleural = self.regions["pleural"]
        self.assertFalse(pleural[100, 85])     # 6 px from the left lung, but inside the mediastinum
        self.assertTrue(pleural[30, 50])       # 10 px above the left lung: outer band

    def test_pleural_band_excludes_the_heart(self):
        left = np.zeros((200, 200), dtype=bool)
        left[40:100, 20:80] = True
        heart = np.zeros((200, 200), dtype=bool)
        yy, xx = np.mgrid[:200, :200]
        heart[(yy - 105) ** 2 + (xx - 75) ** 2 <= 20 ** 2] = True
        regions = build_regions(left, np.zeros_like(left), heart, margin_frac=0.05)
        self.assertFalse(regions["pleural"][108, 70])   # heart pixel, 9 px below the lung
        self.assertTrue(regions["pleural"][108, 30])    # non-heart pixel, same distance below
        self.assertEqual(int((regions["pleural"] & regions["cardiac"] & ~regions["lung"]).sum()), 0)

    def test_thoracic_contains_gap_and_heart_but_not_corners(self):
        t = self.regions["thoracic"]
        self.assertTrue(t[100, 100])
        self.assertTrue(t[140, 100])
        self.assertFalse(t[2, 2])
        self.assertFalse(t[197, 197])

    def test_non_anatomical_is_exact_complement(self):
        self.assertTrue((self.regions["non_anatomical"] == ~self.regions["thoracic"]).all())

    def test_nesting_is_consistent(self):
        self.assertEqual(check_nesting(self.regions), [])

    def test_fractions_add_up(self):
        f = region_fractions(self.regions)
        self.assertAlmostEqual(f["thoracic"] + f["non_anatomical"], 1.0)

    def test_target_and_cross_regions(self):
        self.assertEqual(TARGET_REGION["pleural_effusion"], "pleural")
        self.assertEqual(TARGET_REGION["cardiomegaly"], "cardiac")
        self.assertEqual(CROSS_REGION["cardiomegaly"], "lung")
        self.assertEqual(CROSS_REGION["pneumonia_consolidation"], "cardiac")
        self.assertEqual(CROSS_REGION["pleural_effusion"], "cardiac")

    def test_empty_masks_do_not_crash(self):
        z = np.zeros((50, 50), dtype=bool)
        regions = build_regions(z, z, z)
        self.assertFalse(regions["thoracic"].any())
        self.assertTrue(regions["non_anatomical"].all())


class ModelGridTests(unittest.TestCase):
    def test_square_mask_keeps_its_shape_and_share(self):
        mask = np.zeros((100, 100), dtype=bool)
        mask[:50] = True
        out = to_model_grid(mask, size=20)
        self.assertEqual(out.shape, (20, 20))
        self.assertTrue(out[:10].all() and not out[10:].any())

    def test_non_square_image_is_centre_cropped(self):
        mask = np.zeros((100, 200), dtype=bool)
        mask[:, :40] = True           # left edge: removed by the centre crop (columns 50-149 stay)
        self.assertFalse(to_model_grid(mask, size=10).any())
        mask[:, 90:110] = True        # centre: kept
        self.assertTrue(to_model_grid(mask, size=10).any())


if __name__ == "__main__":
    unittest.main()
