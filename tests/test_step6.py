import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shortcut_cxr.conditions import (  # noqa: E402
    ALL_CONDITIONS, GRID, ConditionMasks, build_region_cache, ok_path, unpack_regions)
from shortcut_cxr.experiments import (  # noqa: E402
    BASELINE_KEY, TARGET_COLS, alt_passes, assemble_phase, main_passes, run_phase)
from shortcut_cxr.fills import BLACK, blur_batch, fill_images  # noqa: E402
from shortcut_cxr.masking_metrics import (  # noqa: E402
    auc_boot, baseline_reference, condition_summary, no_finding_predictions, no_finding_summary)
from shortcut_cxr.masking_summary import ScoreStore, summarise_model  # noqa: E402
from shortcut_cxr.metrics import auc_weighted, patient_weights  # noqa: E402
from shortcut_cxr.regions import TARGET_REGION  # noqa: E402
from shortcut_cxr.findings import FINDINGS  # noqa: E402

PATHS = ["Atelectasis", "Consolidation", "", "Pneumothorax", "Edema", "", "", "Effusion",
         "Pneumonia", "", "Cardiomegaly", "", "", "", "Lung Lesion", "Fracture",
         "Lung Opacity", "Enlarged Cardiomediastinum", "Nodule", "Mass"]
WINDOWS = {"Pneumonia": (slice(60, 100), slice(40, 80)),         # inside the left lung
           "Cardiomegaly": (slice(115, 135), slice(100, 124)),   # inside the heart, outside both lungs
           "Effusion": (slice(140, 165), slice(140, 190)),       # inside the right lung, lower part
           "Atelectasis": (slice(70, 100), slice(150, 190)),     # right lung, upper part
           "Pneumothorax": (slice(140, 165), slice(30, 80)),     # left lung, lower part
           "Nodule": (slice(105, 130), slice(40, 80))}           # left lung, middle
# the window that carries each finding's signal (the first output name of the finding)
SIGNAL_WINDOW = {"pneumonia_consolidation": "Pneumonia", "cardiomegaly": "Cardiomegaly", "pleural_effusion": "Effusion",
                 "atelectasis": "Atelectasis", "pneumothorax": "Pneumothorax", "nodule_mass": "Nodule"}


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


def window_model(batch):
    """Region-agnostic fake model: each finding's score is the brightness of a fixed window."""
    out = np.zeros((len(batch), len(PATHS)), dtype=np.float32)
    for name, (r, c) in WINDOWS.items():
        mean = batch[:, 0, r, c].mean(axis=(1, 2))
        out[:, PATHS.index(name)] = 1 / (1 + np.exp(-((mean + 300.0) / 15.0 - 1.5)))
    out[:, PATHS.index("Consolidation")] = 0.001
    out[:, PATHS.index("Mass")] = 0.001
    return out


def hidden_fraction_model(batch):
    """Probe: every output is the fraction of pixels equal to black (images below are never black)."""
    frac = (batch[:, 0] == BLACK).mean(axis=(1, 2)).astype(np.float32)
    return np.repeat(frac[:, None], len(PATHS), axis=1)


class Synthetic:
    """n test images (positions offset..offset+n-1) with known signal windows and a real region cache."""

    def __init__(self, tmp, n=240, offset=10, seed=0):
        rng = np.random.default_rng(seed)
        self.offset, self.n = offset, n
        total = offset + n
        left, right, heart = chest()
        entries = pd.DataFrame([{"position": p, "rle_left": encode_rle(left), "rle_right": encode_rle(right),
                                 "rle_heart": encode_rle(heart), "h": GRID, "w": GRID} for p in range(total)])
        self.region_file = Path(tmp) / "regions.npy"
        build_region_cache(entries, total, self.region_file, workers=2)
        self.regions = np.load(self.region_file, mmap_mode="r")
        prevalence = {"pneumonia_consolidation": 0.4, "cardiomegaly": 0.3, "pleural_effusion": 0.35,
                      "atelectasis": 0.3, "pneumothorax": 0.25, "nodule_mass": 0.3}
        self.labels = {f: rng.random(total) < prevalence[f] for f in FINDINGS}
        images = (-300.0 + rng.normal(0, 25, (total, GRID, GRID))).astype(np.float32)
        for finding in FINDINGS:
            r, c = WINDOWS[SIGNAL_WINDOW[finding]]
            amp = rng.uniform(5, 70, total) * self.labels[finding]
            images[:, r, c] += amp[:, None, None]
        self.images = images.astype(np.float16)
        self.rows = np.arange(offset, total)
        self.patients = np.repeat(np.arange(total // 2 + 1), 2)[:total]
        self.table = pd.DataFrame({"pos": self.rows, "image_id": [f"i{p}.png" for p in self.rows],
                                   "patient_id": self.patients[self.rows],
                                   "view": np.where(self.rows % 3 == 0, "AP", "PA"),
                                   **{k: v[self.rows].astype(int) for k, v in self.labels.items()}})
        self.table["no_finding"] = (self.table[list(self.labels)].sum(axis=1) == 0).astype(int)
        self.table["in_fill_subset"] = self.table["patient_id"] % 2 == 0
        self.masker = ConditionMasks(self.regions, self.images, seed=42)


class FillTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.img = rng.uniform(-500, 500, (3, 32, 32)).astype(np.float32)
        self.mask = np.zeros((3, 32, 32), dtype=bool)
        self.mask[:, 8:20, 4:12] = True

    def test_black_changes_only_hidden_pixels(self):
        out = fill_images(self.img, self.mask, "black")
        self.assertTrue((out[self.mask] == BLACK).all())
        self.assertTrue((out[~self.mask] == self.img[~self.mask]).all())

    def test_mean_grey_uses_each_images_visible_mean(self):
        out = fill_images(self.img, self.mask, "mean_grey")
        for k in range(3):
            self.assertTrue(np.allclose(out[k][self.mask[k]], self.img[k][~self.mask[k]].mean(), atol=1e-3))
        self.assertTrue((out[~self.mask] == self.img[~self.mask]).all())

    def test_mean_grey_handles_fully_hidden_image(self):
        out = fill_images(self.img, np.ones_like(self.mask), "mean_grey")
        self.assertTrue((out == 0.0).all())

    def test_blur_changes_only_hidden_pixels_and_uses_blurred_values(self):
        out = fill_images(self.img, self.mask, "blur", sigma=3.0)
        self.assertTrue((out[~self.mask] == self.img[~self.mask]).all())
        self.assertTrue(np.allclose(out[self.mask], blur_batch(self.img, 3.0)[self.mask]))
        self.assertGreater(np.abs(out[self.mask] - self.img[self.mask]).mean(), 1.0)

    def test_blur_does_not_mix_images(self):
        alone = blur_batch(self.img[1:2], 3.0)[0]
        self.assertTrue(np.allclose(blur_batch(self.img, 3.0)[1], alone, atol=1e-4))

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            fill_images(self.img, self.mask, "purple")
        with self.assertRaises(ValueError):
            fill_images(self.img, self.mask[:, :10], "black")


class PassListTests(unittest.TestCase):
    def test_main_passes(self):
        p = main_passes(5)
        self.assertEqual(len(p), 1 + len(FINDINGS) * (3 + 5) + 4)
        self.assertEqual(p.iloc[0][["fill", "condition", "finding", "placement"]].tolist(), list(BASELINE_KEY))
        self.assertEqual(set(p.condition) - {"baseline"}, set(ALL_CONDITIONS))
        self.assertEqual(p.pass_id.tolist(), list(range(len(p))))
        self.assertTrue((p.fill == "black").all())

    def test_alt_passes(self):
        p = alt_passes(("mean_grey", "blur"), 5)
        self.assertEqual(len(p), 2 * len(FINDINGS) * (3 + 5))
        self.assertEqual(set(p.fill), {"mean_grey", "blur"})
        self.assertFalse(p.condition.isin(["border", "corners", "marker_text", "nonanatomical", "baseline"]).any())


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.syn = Synthetic(self.tmp.name, n=40)
        # clean images with no black pixels, for the probe
        self.flat = np.full(self.syn.images.shape, -300.0, dtype=np.float16)

    def tearDown(self):
        self.tmp.cleanup()

    def test_every_pass_hides_exactly_the_intended_pixels(self):
        masker = ConditionMasks(self.syn.regions, self.flat, seed=42)
        passes = main_passes(2)
        rows = self.syn.rows
        run_phase("t", rows, passes, masker, self.flat, {"probe": (hidden_fraction_model, PATHS)},
                  Path(self.tmp.name) / "sh", shard_size=16, batch_size=8, log=lambda s: None)
        paths = assemble_phase("t", rows, passes, ["probe"], Path(self.tmp.name) / "sh", Path(self.tmp.name) / "out")
        with np.load(paths["probe"]) as z:
            scores = z["scores"]
        self.assertEqual(scores.shape, (len(passes), len(rows), len(FINDINGS)))
        for r in passes.itertuples(index=False):
            got = scores[r.pass_id, :, 0]
            if r.condition == "baseline":
                self.assertTrue((got == 0).all())
                continue
            expect = masker.for_rows(r.condition, r.finding or None, rows, r.placement).mean(axis=(1, 2))
            self.assertTrue(np.allclose(got, expect, atol=1e-6), (r.condition, r.finding, r.placement))
        regs = unpack_regions(np.asarray(self.syn.regions[rows]))
        pid = passes.index[(passes.condition == "target_masked") & (passes.finding == "cardiomegaly")][0]
        self.assertTrue(np.allclose(scores[pid, :, 0], regs[TARGET_REGION["cardiomegaly"]].mean(axis=(1, 2)), atol=1e-6))

    def test_random_placements_differ_but_placement_zero_matches_step5(self):
        m = self.syn.masker
        a = m.for_rows("random_area_matched", "cardiomegaly", self.syn.rows[:3], 0)
        b = m.for_rows("random_area_matched", "cardiomegaly", self.syn.rows[:3], 1)
        c = m.batch("random_area_matched", "cardiomegaly", int(self.syn.rows[0]), int(self.syn.rows[0]) + 3)
        self.assertTrue((a == c).all())
        self.assertFalse((a == b).all())

    def test_thread_pool_gives_identical_masks(self):
        m1 = ConditionMasks(self.syn.regions, self.syn.images, seed=42)
        m2 = ConditionMasks(self.syn.regions, self.syn.images, seed=42)
        m2.workers = 4
        rows = self.syn.rows[:8]
        self.assertTrue((m1.for_rows("random_area_matched", "pleural_effusion", rows, 3)
                         == m2.for_rows("random_area_matched", "pleural_effusion", rows, 3)).all())

    def test_resume_skips_finished_shards(self):
        calls = {"n": 0}

        def counting(batch):
            calls["n"] += 1
            return hidden_fraction_model(batch)

        masker = ConditionMasks(self.syn.regions, self.flat, seed=42)
        passes, rows = main_passes(1), self.syn.rows
        kw = dict(masker=masker, images=self.flat, models={"p": (counting, PATHS)},
                  shard_dir=Path(self.tmp.name) / "sh", shard_size=16, batch_size=16, log=lambda s: None)
        self.assertEqual(run_phase("t", rows, passes, **kw), 3)
        first = calls["n"]
        self.assertEqual(run_phase("t", rows, passes, **kw), 0)
        self.assertEqual(calls["n"], first)

    def test_time_budget_stops_cleanly_and_a_second_call_gives_the_same_result(self):
        import time
        from shortcut_cxr.experiments import TimeBudgetReached
        masker = ConditionMasks(self.syn.regions, self.flat, seed=42)
        passes, rows = main_passes(1), self.syn.rows
        models = {"p": (hidden_fraction_model, PATHS)}
        kw = dict(masker=masker, images=self.flat, models=models, shard_size=16, batch_size=16, log=lambda s: None)
        stopped = Path(self.tmp.name) / "stopped"
        with self.assertRaises(TimeBudgetReached):
            run_phase("t", rows, passes, shard_dir=stopped, stop_at=time.time() - 1, **kw)   # budget already used up
        self.assertEqual(len(list(stopped.glob("t_*.npz"))), 1)                    # exactly one finished shard is kept
        self.assertEqual(run_phase("t", rows, passes, shard_dir=stopped, **kw), 2)    # continues with the other two
        whole = Path(self.tmp.name) / "whole"
        run_phase("t", rows, passes, shard_dir=whole, **kw)
        a = assemble_phase("t", rows, passes, ["p"], stopped, Path(self.tmp.name) / "oa")["p"]
        b = assemble_phase("t", rows, passes, ["p"], whole, Path(self.tmp.name) / "ob")["p"]
        with np.load(a) as za, np.load(b) as zb:
            np.testing.assert_array_equal(za["scores"], zb["scores"])

    def test_old_shards_with_another_shape_are_refused(self):
        import numpy as np
        sh = Path(self.tmp.name) / "old"
        sh.mkdir()
        np.savez(sh / "t_00000.npz", scores=np.zeros((2, 16, 1, 2), dtype=np.float32), rows=self.syn.rows[:16])
        masker = ConditionMasks(self.syn.regions, self.flat, seed=42)
        with self.assertRaises(ValueError):
            run_phase("t", self.syn.rows, main_passes(1), masker, self.flat, {"p": (hidden_fraction_model, PATHS)},
                      sh, shard_size=16, batch_size=16, log=lambda s: None)

    def test_assemble_rejects_different_rows(self):
        masker = ConditionMasks(self.syn.regions, self.flat, seed=42)
        passes, rows = main_passes(1), self.syn.rows
        run_phase("t", rows, passes, masker, self.flat, {"p": (hidden_fraction_model, PATHS)},
                  Path(self.tmp.name) / "sh", shard_size=16, batch_size=16, log=lambda s: None)
        with self.assertRaises(ValueError):
            assemble_phase("t", rows[:-1], passes, ["p"], Path(self.tmp.name) / "sh", Path(self.tmp.name) / "o")

    def test_alt_fill_phase_runs_on_a_subset_of_rows(self):
        masker = ConditionMasks(self.syn.regions, self.syn.images, seed=42)
        passes = alt_passes(("mean_grey", "blur"), 2)
        sub = self.syn.rows[::3]
        run_phase("f", sub, passes, masker, self.syn.images, {"w": (window_model, PATHS)},
                  Path(self.tmp.name) / "sh", shard_size=8, batch_size=4, log=lambda s: None)
        paths = assemble_phase("f", sub, passes, ["w"], Path(self.tmp.name) / "sh", Path(self.tmp.name) / "o")
        with np.load(paths["w"]) as z:
            self.assertEqual(z["scores"].shape, (len(passes), len(sub), len(FINDINGS)))
            self.assertTrue(np.array_equal(z["pos"], sub))
            self.assertTrue(np.isfinite(z["scores"]).all())


class MetricTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.pat = np.repeat(np.arange(150), 3)
        self.y = rng.random(450) > 0.7
        self.s = rng.random(450) + 0.5 * self.y
        self.W = patient_weights(self.pat, 60, seed=1)

    def test_auc_boot_matches_the_slow_version(self):
        slow = np.array([auc_weighted(self.y, self.s, w) for w in self.W])
        self.assertTrue(np.allclose(auc_boot(self.y, self.s, self.W), slow, atol=1e-9))

    def test_unchanged_scores_give_zero_change(self):
        ref = baseline_reference(self.y, self.s, 0.7, self.W)
        r = condition_summary(self.y, self.s, [self.s], ref, self.W)
        for k in ("delta_auroc", "delta_auroc_lo", "delta_auroc_hi", "dp_abs_mean", "dp_signed_mean", "flip_rate"):
            self.assertAlmostEqual(r[k], 0.0, places=9, msg=k)
        self.assertAlmostEqual(r["sens_masked"], r["sens_base"])

    def test_scrambled_scores_lose_auroc_and_interval_excludes_zero(self):
        rng = np.random.default_rng(5)
        ref = baseline_reference(self.y, self.s, 0.7, self.W)
        r = condition_summary(self.y, self.s, [rng.random(450)], ref, self.W)
        self.assertGreater(r["delta_auroc"], 0.1)
        self.assertGreater(r["delta_auroc_lo"], 0)
        self.assertAlmostEqual(r["auroc_masked"], roc_auc_score(self.y, np.random.default_rng(5).random(450)), places=9)

    def test_placements_are_averaged(self):
        ref = baseline_reference(self.y, self.s, 0.7, self.W)
        a, b = self.s + 0.1, self.s - 0.2
        r = condition_summary(self.y, self.s, [a, b], ref, self.W)
        self.assertAlmostEqual(r["dp_signed_mean"], -0.05, places=9)
        self.assertAlmostEqual(r["dp_abs_mean"], 0.15, places=9)
        self.assertEqual(r["n_placements"], 2)
        self.assertAlmostEqual(r["auroc_masked"], (roc_auc_score(self.y, a) + roc_auc_score(self.y, b)) / 2, places=9)

    def test_signed_and_absolute_shift(self):
        ref = baseline_reference(self.y, self.s, 0.7, self.W)
        r = condition_summary(self.y, self.s, [self.s - 0.3], ref, self.W)
        self.assertAlmostEqual(r["dp_signed_mean"], -0.3, places=9)
        self.assertAlmostEqual(r["dp_abs_mean"], 0.3, places=9)
        self.assertAlmostEqual(r["delta_auroc"], 0.0, places=9)   # a constant shift keeps the ranking


class NoFindingTests(unittest.TestCase):
    def test_all_three_must_be_negative(self):
        thr = [0.5, 0.5, 0.5]
        s = np.array([[0.1, 0.2, 0.3], [0.6, 0.2, 0.3], [0.1, 0.5, 0.3], [0.1, 0.2, 0.9]])
        self.assertEqual(no_finding_predictions(s, thr).tolist(), [True, False, False, False])

    def test_flip_rate_and_metrics(self):
        thr = [0.5, 0.5, 0.5]
        base = np.array([[0.1] * 3, [0.1] * 3, [0.9] * 3, [0.9] * 3])
        masked = np.array([[0.1] * 3, [0.9] * 3, [0.9] * 3, [0.9] * 3])
        y = np.array([1, 1, 0, 0])
        r = no_finding_summary(y, masked, thr, base, patient_weights(np.arange(4), 20, seed=0))
        self.assertAlmostEqual(r["flip_rate"], 0.25)
        self.assertAlmostEqual(r["sens"], 0.5)
        self.assertAlmostEqual(r["spec"], 1.0)
        self.assertAlmostEqual(r["accuracy"], 0.75)


class KnownAnswerTests(unittest.TestCase):
    """Signal sits in known regions: hiding that region must destroy the AUROC, hiding another must not."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.syn = Synthetic(cls.tmp.name, n=300)
        syn = cls.syn
        main = main_passes(3)
        alt = alt_passes(("mean_grey", "blur"), 2)
        sub = syn.table.loc[syn.table.in_fill_subset, "pos"].to_numpy()
        for phase, rows, passes in (("main", syn.rows, main), ("fills", sub, alt)):
            run_phase(phase, rows, passes, syn.masker, syn.images, {"w": (window_model, PATHS)},
                      Path(cls.tmp.name) / "sh", shard_size=64, batch_size=32, log=lambda s: None)
        out = Path(cls.tmp.name) / "out"
        cls.paths = {"main": assemble_phase("main", syn.rows, main, ["w"], Path(cls.tmp.name) / "sh", out)["w"],
                     "fills": assemble_phase("fills", sub, alt, ["w"], Path(cls.tmp.name) / "sh", out)["w"]}
        store = ScoreStore()
        for phase, passes in (("main", main), ("fills", alt)):
            with np.load(cls.paths[phase]) as z:
                store.add_phase(z["pos"], z["scores"], passes)
        cls.thr = {k: 0.5 for k in TARGET_COLS}
        cls.summary, cls.nf = summarise_model("w", store, syn.table, cls.thr, boot=80, seed=42)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def get(self, finding, condition, fill="black", sample="full_test", view="all"):
        s = self.summary
        r = s[(s.finding == finding) & (s.condition == condition) & (s.fill == fill)
              & (s["sample"] == sample) & (s.view_subset == view)]
        self.assertEqual(len(r), 1, (finding, condition, fill, sample, view))
        return r.iloc[0]

    def test_baseline_is_strong(self):
        for f in TARGET_COLS:
            self.assertGreater(self.get(f, "target_masked").auroc_base, 0.85, f)

    def test_hiding_the_target_region_destroys_the_signal(self):
        for f in TARGET_COLS:
            r = self.get(f, "target_masked")
            self.assertGreater(r.delta_auroc, 0.3, f)
            self.assertGreater(r.delta_auroc_lo, 0.15, f)
            self.assertLess(r.auroc_masked, 0.62, f)

    def test_keeping_only_the_target_region_keeps_the_signal(self):
        for f in TARGET_COLS:
            self.assertLess(abs(self.get(f, "target_only").delta_auroc), 0.1, f)

    def test_hiding_an_unrelated_region_changes_little(self):
        for f in ("pneumonia_consolidation", "pleural_effusion"):          # cross region = heart
            self.assertLess(abs(self.get(f, "cross_masked").delta_auroc), 0.1, f)
        self.assertLess(abs(self.get("cardiomegaly", "cross_masked").delta_auroc), 0.1)   # cross region = lungs

    def test_random_control_hurts_less_than_the_target(self):
        for f in TARGET_COLS:
            r, t = self.get(f, "random_area_matched"), self.get(f, "target_masked")
            self.assertEqual(r.n_placements, 3)
            # a large random ellipse can land on a small signal window, so allow a margin
            self.assertLessEqual(r.delta_auroc, t.delta_auroc + 0.05, f)
        # the small cardiac target is where the control is clearly gentler
        self.assertLess(self.get("cardiomegaly", "random_area_matched").delta_auroc,
                        0.6 * self.get("cardiomegaly", "target_masked").delta_auroc)

    def test_non_anatomical_masks_leave_these_signals_alone(self):
        for f in TARGET_COLS:
            for c in ("border", "corners", "marker_text", "nonanatomical"):
                self.assertLess(abs(self.get(f, c).delta_auroc), 0.05, (f, c))
                self.assertLess(self.get(f, c).dp_abs_mean, 0.02, (f, c))

    def test_probability_shift_is_large_when_the_target_is_hidden(self):
        r = self.get("pneumonia_consolidation", "target_masked")
        self.assertGreater(r.dp_abs_mean_pos, 0.2)
        self.assertLess(r.dp_signed_mean_pos, -0.1)

    def test_extra_fills_are_summarised_on_the_same_subset(self):
        for fill in ("black", "mean_grey", "blur"):
            r = self.get("pneumonia_consolidation", "target_masked", fill=fill, sample="fill_subset")
            self.assertEqual(r.n_images, int(self.syn.table.in_fill_subset.sum()))
        self.assertGreater(self.get("pneumonia_consolidation", "target_masked", "mean_grey", "fill_subset").delta_auroc, 0.3)

    def test_cardiomegaly_has_a_pa_only_view(self):
        r = self.get("cardiomegaly", "target_masked", view="PA")
        self.assertEqual(r.n_images, int((self.syn.table.view == "PA").sum()))
        self.assertEqual(len(self.summary[(self.summary.view_subset == "PA") & (self.summary.finding != "cardiomegaly")]), 0)

    def test_no_finding_table(self):
        self.assertEqual(self.nf.condition.tolist(), ["baseline", "border", "corners", "marker_text", "nonanatomical"])
        self.assertAlmostEqual(float(self.nf.loc[self.nf.condition == "baseline", "flip_rate"].iloc[0]), 0.0)
        self.assertLess(float(self.nf.loc[self.nf.condition == "border", "flip_rate"].iloc[0]), 0.05)

    def test_summary_is_reproducible(self):
        store = ScoreStore()
        with np.load(self.paths["main"]) as z:
            store.add_phase(z["pos"], z["scores"], main_passes(3))
        with np.load(self.paths["fills"]) as z:
            store.add_phase(z["pos"], z["scores"], alt_passes(("mean_grey", "blur"), 2))
        again, _ = summarise_model("w", store, self.syn.table, self.thr, boot=80, seed=42)
        pd.testing.assert_frame_equal(self.summary, again)


class ScriptEndToEndTests(unittest.TestCase):
    def test_run_then_summarise_through_the_scripts(self):
        from shortcut_cxr.cache import predict_from_cache
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            syn = Synthetic(tmp, n=120, offset=6)
            work, cache = tmp / "work", tmp / "work" / "cache"
            (work / "tables").mkdir(parents=True)
            (work / "predictions").mkdir()
            (work / "results").mkdir()
            cache.mkdir()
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
            pd.DataFrame([dict(model="fake", subset="pass", finding=name, threshold=0.5) for name in
                          [("cardiomegaly_all_views" if f == "cardiomegaly" else f) for f in FINDINGS]]).to_csv(
                work / "results" / "baseline_metrics.csv", index=False)

            def load(path):
                spec = importlib.util.spec_from_file_location(path.stem, path)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                return mod

            run = load(ROOT / "scripts" / "step6_run_masking.py")
            args = ["--weights", "fake", "--work-dir", str(work), "--cache-dir", str(cache),
                    "--placements", "2", "--alt-placements", "2", "--alt-images", "50",
                    "--shard-size", "32", "--batch-size", "16", "--workers", "2"]
            fake = lambda w, d: {"fake": (window_model, PATHS)}  # noqa: E731
            # a run that is stopped by its time budget reports "paused" (75) and keeps what it finished ...
            self.assertEqual(run.main(args + ["--max-hours", "0.000001"], load_models_fn=fake), 75)
            self.assertEqual(len(list((work / "masking" / "shards").glob("*.npz"))), 1)
            self.assertEqual(json.loads((work / "masking" / "findings.json").read_text()), list(FINDINGS))
            # ... and running it again continues and finishes
            code = run.main(args, load_models_fn=fake)
            self.assertEqual(code, 0)
            self.assertTrue((work / "masking" / "main_fake.npz").exists())
            self.assertTrue((work / "masking" / "fills_fake.npz").exists())
            rows = pd.read_csv(work / "masking" / "rows.csv")
            self.assertEqual(len(rows), 120)
            self.assertGreaterEqual(int(rows.in_fill_subset.sum()), 50)

            summ = load(ROOT / "scripts" / "step6_summarise.py")
            self.assertEqual(summ.main(["--weights", "fake", "--boot", "40", "--work-dir", str(work)]), 0)
            table = pd.read_csv(work / "results" / "masking_summary.csv")
            self.assertEqual(set(table.model), {"fake"})
            self.assertGreater(len(table), 40)
            self.assertTrue((work / "results" / "masking_no_finding.csv").exists())
            hit = table[(table.finding == "pneumonia_consolidation") & (table.condition == "target_masked")
                        & (table.fill == "black") & (table["sample"] == "full_test")]
            self.assertGreater(float(hit.delta_auroc.iloc[0]), 0.3)


if __name__ == "__main__":
    unittest.main()
