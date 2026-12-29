import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from shortcut_cxr.conditions import (  # noqa: E402
    CONTROL_CONDITIONS, GENERAL_CONDITIONS, ok_path, random_matched_anywhere)
from shortcut_cxr.experiments import alt_passes, control_passes, main_passes  # noqa: E402
from shortcut_cxr.findings import FINDINGS  # noqa: E402
from test_step6 import PATHS, WINDOWS, Synthetic, window_model  # noqa: E402


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class EllipseTests(unittest.TestCase):
    def test_area_matches_for_small_medium_and_huge_masks(self):
        rng = np.random.default_rng(0)
        for area in (400, 5000, 12000, 23500):
            mask = np.zeros((224, 224), dtype=bool)
            mask.flat[:area] = True
            for _ in range(20):
                m = random_matched_anywhere(mask, rng)
                self.assertEqual(m.shape, (224, 224))
                self.assertLess(abs(int(m.sum()) - area) / area, 0.10, area)

    def test_empty_mask_gives_empty_control(self):
        self.assertFalse(random_matched_anywhere(np.zeros((224, 224), dtype=bool), np.random.default_rng(0)).any())

    def test_placement_is_really_random_over_the_image(self):
        rng = np.random.default_rng(1)
        mask = np.zeros((224, 224), dtype=bool)
        mask[:50, :50] = True
        centres = []
        for _ in range(300):
            m = random_matched_anywhere(mask, rng)
            ys, xs = np.nonzero(m)
            centres.append((ys.mean(), xs.mean()))
        centres = np.array(centres)
        self.assertGreater(centres[:, 0].std(), 30)
        self.assertGreater(centres[:, 1].std(), 30)

    def test_same_seed_same_ellipse(self):
        mask = np.zeros((224, 224), dtype=bool)
        mask[:60, :60] = True
        a = random_matched_anywhere(mask, np.random.default_rng(5))
        b = random_matched_anywhere(mask, np.random.default_rng(5))
        self.assertTrue(np.array_equal(a, b))


class PassListTests(unittest.TestCase):
    def test_earlier_pass_lists_are_unchanged_so_old_shards_still_fit(self):
        self.assertEqual(len(main_passes(5)), 1 + len(FINDINGS) * 8 + 4)
        self.assertEqual(len(alt_passes(("mean_grey", "blur"), 5)), 2 * len(FINDINGS) * 8)

    def test_control_passes(self):
        p = control_passes(3)
        self.assertEqual(len(p), 4 * 3)
        self.assertEqual(set(p["condition"]), set(CONTROL_CONDITIONS))
        self.assertTrue((p["fill"] == "black").all() and (p["finding"] == "").all())
        self.assertEqual(sorted(p["placement"].unique()), [0, 1, 2])
        self.assertNotIn("baseline", set(p["condition"]))
        self.assertEqual(list(p["pass_id"]), list(range(12)))

    def test_one_control_per_general_condition(self):
        self.assertEqual(CONTROL_CONDITIONS, [f"area_control_{c}" for c in GENERAL_CONDITIONS])


class ControlMaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.syn = Synthetic(cls.tmp.name, n=40, offset=4)
        cls.rows = cls.syn.rows[:24]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_control_has_the_area_of_its_condition_for_every_image(self):
        m = self.syn.masker
        for base in GENERAL_CONDITIONS:
            want = m.for_rows(base, None, self.rows).sum(axis=(1, 2))
            got = m.for_rows(f"area_control_{base}", None, self.rows).sum(axis=(1, 2))
            for w, g in zip(want, got):
                if w == 0:
                    self.assertEqual(g, 0)
                else:
                    self.assertLess(abs(int(g) - int(w)) / int(w), 0.10, base)

    def test_deterministic_and_placement_dependent(self):
        m = self.syn.masker
        a = m.for_rows("area_control_border", None, self.rows, 0)
        b = m.for_rows("area_control_border", None, self.rows, 0)
        c = m.for_rows("area_control_border", None, self.rows, 1)
        self.assertTrue(np.array_equal(a, b))
        self.assertFalse(np.array_equal(a, c))

    def test_controls_for_different_conditions_are_different_draws(self):
        m = self.syn.masker
        a = m.for_rows("area_control_border", None, self.rows, 0)
        b = m.for_rows("area_control_nonanatomical", None, self.rows, 0)
        self.assertFalse(np.array_equal(a.sum(axis=(1, 2)), b.sum(axis=(1, 2))))

    def test_batch_order_does_not_change_a_mask(self):
        m = self.syn.masker
        full = m.for_rows("area_control_corners", None, self.rows, 2)
        part = m.for_rows("area_control_corners", None, self.rows[5:9], 2)
        self.assertTrue(np.array_equal(full[5:9], part))

    def test_threads_give_the_same_masks(self):
        m = self.syn.masker
        one = m.for_rows("area_control_nonanatomical", None, self.rows, 0)
        m.workers = 3
        try:
            many = m.for_rows("area_control_nonanatomical", None, self.rows, 0)
        finally:
            m.workers = 1
        self.assertTrue(np.array_equal(one, many))

    def test_controls_do_not_need_a_finding_and_unknown_names_still_fail(self):
        m = self.syn.masker
        self.assertEqual(m.for_rows("area_control_corners", "cardiomegaly", self.rows[:2]).shape, (2, 224, 224))
        with self.assertRaises(ValueError):
            m.for_rows("area_control_nonsense", None, self.rows[:2])


CORNER = (slice(0, 20), slice(0, 20))


def corner_model(batch):
    """Fake model whose cardiomegaly score reads a bright patch in the top-left corner (a NON-anatomical shortcut)."""
    out = window_model(batch)
    mean = batch[:, 0, CORNER[0], CORNER[1]].mean(axis=(1, 2))
    out[:, PATHS.index("Cardiomegaly")] = 1 / (1 + np.exp(-((mean + 300.0) / 15.0 - 1.5)))
    return out


def make_work(tmp: Path, syn: Synthetic) -> tuple:
    from shortcut_cxr.config import load_config  # noqa: F401  (import check only)
    work, cache = tmp / "work", tmp / "work" / "cache"
    for d in ("tables", "predictions", "results", "cache"):
        (work / d).mkdir(parents=True)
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
    return work, cache


def run_study(tmp: Path, model_fn, shortcut: bool):
    syn = Synthetic(tmp, n=300, offset=6)
    if shortcut:                                      # plant the corner signal on the cardiomegaly positives
        amp = np.random.default_rng(3).uniform(30, 70, len(syn.labels["cardiomegaly"])) * syn.labels["cardiomegaly"]
        syn.images[:, CORNER[0], CORNER[1]] = (syn.images[:, CORNER[0], CORNER[1]].astype(np.float32)
                                               + amp[:, None, None]).astype(np.float16)
    work, cache = make_work(tmp, syn)
    run = load(ROOT / "scripts" / "step6_run_masking.py")
    code = run.main(["--weights", "fake", "--work-dir", str(work), "--cache-dir", str(cache), "--placements", "2",
                     "--control-placements", "3", "--alt-fills", "--shard-size", "64", "--batch-size", "32",
                     "--workers", "2"], load_models_fn=lambda w, d: {"fake": (model_fn, PATHS)})
    assert code == 0
    st = load(ROOT / "scripts" / "step8_statistics.py")
    assert st.main(["--weights", "fake", "--work-dir", str(work)]) == 0
    return (pd.read_csv(work / "results" / "stats_paired_tests.csv"),
            pd.read_csv(work / "results" / "stats_decision_rule.csv"), work)


class ControlEndToEnd(unittest.TestCase):
    def test_model_with_no_shortcut_is_not_flagged(self):
        with tempfile.TemporaryDirectory() as tmp:
            res, dec, work = run_study(Path(tmp), window_model, shortcut=False)
            self.assertTrue((work / "masking" / "controls_fake.npz").exists())
            n = res[(res.family == "N") & (res.subset == "all")]
            self.assertEqual(len(n), len(FINDINGS) * 4)            # findings x 4 conditions
            self.assertTrue((n.n_control_placements == 3).all())
            self.assertFalse(dec.flagged.any())
            # a random piece of the image hits the signal windows; the non-anatomical masks never do
            self.assertTrue((n.mean_dp_abs_control > n.mean_dp_abs_cond).all())

    def test_a_real_corner_shortcut_is_flagged_and_beats_its_control(self):
        with tempfile.TemporaryDirectory() as tmp:
            res, dec, work = run_study(Path(tmp), corner_model, shortcut=True)
            card = dec[dec.finding == "cardiomegaly"].set_index("condition")
            for cond in ("border", "corners", "marker_text", "nonanatomical"):
                r = card.loc[cond]
                self.assertTrue(r.flagged_uncontrolled, cond)
                self.assertTrue(bool(r.exceeds_control_dp), cond)
                self.assertTrue(r.flagged, cond)
            # the other two findings do not read the corner
            self.assertFalse(dec[dec.finding != "cardiomegaly"].flagged.any())
            n = res[(res.family == "N") & (res.subset == "all") & (res.finding == "cardiomegaly")]
            self.assertTrue((n.mean_dp_abs_cond > n.mean_dp_abs_control).all())
            self.assertTrue((n.delta_auroc > 0).all())               # condition loses more AUROC than the control

    def test_step8_without_controls_still_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            syn = Synthetic(tmp, n=300, offset=6)
            work, cache = make_work(tmp, syn)
            run = load(ROOT / "scripts" / "step6_run_masking.py")
            self.assertEqual(run.main(["--weights", "fake", "--work-dir", str(work), "--cache-dir", str(cache),
                                       "--placements", "2", "--control-placements", "0", "--alt-fills",
                                       "--shard-size", "64", "--batch-size", "32", "--workers", "2"],
                                      load_models_fn=lambda w, d: {"fake": (window_model, PATHS)}), 0)
            st = load(ROOT / "scripts" / "step8_statistics.py")
            self.assertEqual(st.main(["--weights", "fake", "--work-dir", str(work)]), 0)
            res = pd.read_csv(work / "results" / "stats_paired_tests.csv")
            self.assertNotIn("N", set(res.family))
            dec = pd.read_csv(work / "results" / "stats_decision_rule.csv")
            self.assertTrue(dec.exceeds_control_dp.isna().all())


if __name__ == "__main__":
    unittest.main()
