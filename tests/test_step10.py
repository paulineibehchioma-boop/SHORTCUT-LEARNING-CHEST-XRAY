"""Step 10 tests: the Nigerian plug-in, on synthetic images with fake models (no torch, no patient data).

Set NIH_RESULTS=/path/to/results to also run the comparison against the real NIH result files.
"""
import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shortcut_cxr import nigeria as ng  # noqa: E402
from shortcut_cxr import nigeria_analysis as na  # noqa: E402
from shortcut_cxr.findings import FINDINGS  # noqa: E402
from shortcut_cxr.regions import TARGET_REGION  # noqa: E402

PATHS = ["Atelectasis", "Consolidation", "", "Pneumothorax", "Edema", "", "", "Effusion",
         "Pneumonia", "", "Cardiomegaly", "", "", "", "Lung Lesion", "Fracture",
         "Lung Opacity", "Enlarged Cardiomediastinum", "Nodule", "Mass"]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def chest_png(path, seed, shape=(300, 260)):
    """A crude chest: dark background, two lungs, a heart, a bright marker in a corner."""
    rng = np.random.default_rng(seed)
    h, w = shape
    yy, xx = np.mgrid[:h, :w]
    img = np.full(shape, 60.0) + rng.normal(0, 4, shape)
    for cx in (0.3, 0.7):
        img[((yy - 0.45 * h) / (0.32 * h)) ** 2 + ((xx - cx * w) / (0.17 * w)) ** 2 <= 1] = 150 + 20 * rng.random()
    img[((yy - 0.62 * h) / (0.16 * h)) ** 2 + ((xx - 0.5 * w) / (0.16 * w)) ** 2 <= 1] = 190
    img[5:15, 5:30] = 250
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(path)


def fake_segment(img):
    """Segmentation stand-in that knows the synthetic geometry (works on any square size)."""
    s = img.shape[0]
    yy, xx = np.mgrid[:s, :s] / s
    left = ((yy - 0.45) / 0.32) ** 2 + ((xx - 0.3) / 0.17) ** 2 <= 1
    right = ((yy - 0.45) / 0.32) ** 2 + ((xx - 0.7) / 0.17) ** 2 <= 1
    heart = ((yy - 0.62) / 0.16) ** 2 + ((xx - 0.5) / 0.16) ** 2 <= 1
    return left, right & ~heart, heart


def shrink(x):
    """Stands in for centre crop + resize: (1, 1024, 1024) -> (1, 224, 224)."""
    return np.asarray(Image.fromarray(x[0].astype(np.float32)).resize((224, 224), Image.BILINEAR))[None]


def _six_finding_thresholds():
    """A thresholds file that covers every finding in use (the shipped one has three)."""
    import json, os, tempfile
    from shortcut_cxr.findings import FINDINGS
    ref = json.load(open(Path(__file__).resolve().parents[1] / "configs" / "nih_fixed_thresholds.json"))
    for m in ref["thresholds"]:
        for f in FINDINGS:
            ref["thresholds"][m].setdefault(f, 0.5)
    fd, name = tempfile.mkstemp(suffix=".json")
    with os.fdopen(fd, "w") as fh:
        json.dump(ref, fh)
    return name


os.environ["SHORTCUT_THRESHOLDS"] = _six_finding_thresholds()


def add_extra_findings(lab, seed=3):
    """Random 0/1 columns for the findings beyond the original three (a labels file must cover every finding)."""
    from shortcut_cxr.findings import FINDINGS
    rng = np.random.default_rng(seed)
    for f in FINDINGS:
        if f not in ("pneumonia_consolidation", "cardiomegaly", "pleural_effusion") and f not in lab.columns:
            lab[f] = (rng.random(len(lab)) < 0.3).astype(int)
    return lab


def _nih_results_for_current_findings():
    """A copy of real NIH result tables (three findings, trimmed) with rows cloned for every other finding in use,
    so the VinDr report steps are tested against the real file layout."""
    import tempfile
    from shortcut_cxr.findings import FINDINGS
    src = Path(__file__).resolve().parent / "fixtures" / "nih_results_3"
    out = Path(tempfile.mkdtemp())
    for f in src.glob("*.csv"):
        df = pd.read_csv(f)
        col = "finding" if "finding" in df.columns else None
        if col:
            base = df[df[col] == "pleural_effusion"]
            extra = [base.assign(**{col: new}) for new in FINDINGS if new not in set(df[col]) and new != "cardiomegaly"]
            df = pd.concat([df] + extra, ignore_index=True)
        df.to_csv(out / f.name, index=False)
    return str(out)


os.environ["NIH_RESULTS"] = _nih_results_for_current_findings()


def fake_models(weights, device):
    def make(offset):
        def predict(batch):
            b = batch[:, 0]
            out = np.zeros((len(b), len(PATHS)))
            z = lambda v: 1 / (1 + np.exp(-v))  # noqa: E731
            out[:, PATHS.index("Cardiomegaly")] = z((b[:, 120:160, 90:140].mean(axis=(1, 2)) + offset) / 400)
            out[:, PATHS.index("Effusion")] = z((b[:, 130:200, 20:60].mean(axis=(1, 2)) + offset) / 400)
            out[:, PATHS.index("Pneumonia")] = z((b[:, 60:130, 30:90].mean(axis=(1, 2)) + offset) / 400)
            out[:, PATHS.index("Consolidation")] = z((b[:, :, :].mean(axis=(1, 2)) + offset) / 800)
            return out
        return predict
    return {w: (make(100 * i), PATHS) for i, w in enumerate(weights)}


class HelperTests(unittest.TestCase):
    def test_wilson_interval_is_sensible(self):
        lo, hi = ng.wilson_ci(0, 20)
        self.assertEqual(lo, 0.0)
        self.assertTrue(0.1 < hi < 0.2)
        lo, hi = ng.wilson_ci(10, 20)
        self.assertAlmostEqual((lo + hi) / 2, 0.5, places=2)

    def test_kappa(self):
        a = np.array([1, 1, 0, 0, 1, 0], dtype=bool)
        self.assertAlmostEqual(ng.cohens_kappa(a, a), 1.0)
        self.assertAlmostEqual(ng.cohens_kappa(a, ~a), -1.0)

    def test_nih_flag_rate_formula(self):
        self.assertAlmostEqual(ng.nih_flag_rate(0.9, 0.3, 0.1), 0.9 * 0.1 + 0.7 * 0.9)

    def test_pseudonyms_and_hash_are_stable_and_salted(self):
        self.assertEqual(ng.pseudonyms(2), ["NG_0001", "NG_0002"])
        self.assertEqual(ng.salted_hash("x", "s"), ng.salted_hash("x", "s"))
        self.assertNotEqual(ng.salted_hash("x", "s"), ng.salted_hash("x", "t"))

    def test_clean_mask_keeps_largest_piece_and_fills_holes(self):
        m = np.zeros((40, 40), dtype=bool)
        m[5:25, 5:25] = True
        m[10:12, 10:12] = False          # hole
        m[35:37, 35:37] = True           # speckle
        out = ng.clean_mask(m)
        self.assertTrue(out[10, 10])
        self.assertFalse(out[35, 35])

    def test_header_audit_reports_flags_not_values(self):
        ds = SimpleNamespace(PatientName="Jane Doe", PatientID="", Modality="DX", ViewPosition="PA")
        a = ng.audit_dataset_header(ds)
        self.assertTrue(a["has_PatientName"])
        self.assertFalse(a["has_PatientID"])
        self.assertEqual(a["ViewPosition"], "PA")
        self.assertNotIn("Jane Doe", [str(v) for v in a.values()])

    def test_dicom_sniffing(self):
        with tempfile.TemporaryDirectory() as t:
            p, q = Path(t) / "a", Path(t) / "b"
            p.write_bytes(b"\0" * 128 + b"DICM" + b"xxxx")
            q.write_bytes(b"not dicom")
            self.assertTrue(ng.is_dicom(p))
            self.assertFalse(ng.is_dicom(q))
            self.assertEqual([x.name for x in ng.list_images(t)], ["a"])

    def test_read_png_is_square_uint8(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "x.png"
            chest_png(p, 0)
            img, meta = ng.read_one(p, 256, "salt")
            self.assertEqual(img.shape, (256, 256))
            self.assertEqual(img.dtype, np.uint8)
            self.assertEqual(meta["source_format"], "png")
            self.assertEqual(meta["view"], "unknown")

    def test_dicom_branch_uses_injected_readers_and_hashes_the_patient_id(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "scan"
            p.write_bytes(b"\0" * 128 + b"DICM")
            hdr = SimpleNamespace(PatientID="12345", PatientName="X", ViewPosition="ap", Rows=100, Columns=80)
            img, meta = ng.read_one(p, 64, "salt", dicom_reader=lambda path, size: np.zeros((size, size), np.uint8),
                                    dicom_header_reader=lambda path: hdr)
            self.assertEqual(meta["view"], "AP")
            self.assertEqual(len(meta["patient_key"]), 12)
            self.assertNotIn("12345", meta["patient_key"])
            self.assertTrue(meta["has_PatientName"])

    def test_region_qc_accepts_a_plausible_chest_and_rejects_a_missing_lung(self):
        left, right, heart = (ng.to_model_grid(m, 224) for m in fake_segment(np.zeros((512, 512))))
        regs = ng.regions_from_masks(left, right, heart)
        self.assertTrue(ng.region_qc(left, right, heart, regs)["qc_pass"])
        z = np.zeros_like(left)
        regs2 = ng.regions_from_masks(left, z, heart)
        bad = ng.region_qc(left, z, heart, regs2)
        self.assertFalse(bad["qc_pass"])
        self.assertIn("lung", bad["qc_reason"])

    def test_cluster_bootstrap_contains_the_estimate(self):
        v = np.random.default_rng(0).normal(1, 1, 60)
        est, lo, hi = ng.cluster_boot(v, np.arange(60) // 2, np.mean, 300)
        self.assertTrue(lo <= est <= hi)


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        t = Path(cls.tmp.name)
        cls.data, cls.work = t / "data", t / "work"
        cls.data.mkdir()
        for i in range(24):
            chest_png(cls.data / f"case_{i:02d}.png", i, shape=(300, 260) if i % 2 else (260, 300))
        # one blank image that must fail the segmentation screening
        Image.fromarray(np.full((200, 200), 30, np.uint8)).save(cls.data / "case_blank.png")
        cls.blank_name = "case_blank"
        prep = load_script("step10a_nigeria_prepare")
        def seg(img):
            return fake_segment(img) if img.mean() > 40 else (np.zeros((64, 64), bool),) * 3
        cls.rc_prep = prep.main(["--data-dir", str(cls.data), "--work-dir", str(cls.work)],
                                segment_fn=seg, transform=shrink)
        run = load_script("step10b_nigeria_run")
        cls.rc_run = run.main(["--work-dir", str(cls.work), "--skip-gradcam", "--xrv-cache", str(t / "none")],
                              load_models_fn=fake_models)
        cls.rows = pd.read_csv(cls.work / "tables" / "nigeria_rows.csv", keep_default_na=False)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_prepare_and_run_succeed(self):
        self.assertEqual(self.rc_prep, 0)
        self.assertEqual(self.rc_run, 0)

    def test_outputs_use_pseudonyms_only(self):
        self.assertEqual(len(self.rows), 25)
        for f in (self.work / "tables").glob("*.csv"):
            self.assertNotIn("case_", f.read_text(), f.name)
        for f in (self.work / "predictions").glob("*.csv"):
            self.assertNotIn("case_", f.read_text(), f.name)
        key = pd.read_csv(self.work / "private" / "key.csv")
        self.assertTrue(key["original_file"].str.startswith("case_").all())

    def test_blank_image_is_screened_out_and_good_ones_pass(self):
        blank = self.rows[self.rows["image_id"] == "NG_0025"]     # sorted file order: case_blank comes after case_00..23
        self.assertFalse(bool(blank["qc_pass"].iloc[0]))
        self.assertGreaterEqual(int(self.rows["qc_pass"].astype(str).str.lower().eq("true").sum()), 22)
        self.assertEqual(int(self.rows["use_for_masking"].astype(str).str.lower().eq("true").sum()),
                         int(self.rows["qc_pass"].astype(str).str.lower().eq("true").sum()))

    def test_overlay_sheets_exist_and_stay_private(self):
        self.assertTrue(list((self.work / "private").glob("qc_overlays_*.png")))
        self.assertFalse(list((self.work / "results").glob("*.png")))

    def test_a_paused_run_continues_and_gives_the_same_scores(self):
        import numpy as np
        run = load_script("step10b_nigeria_run")
        args = ["--work-dir", str(self.work), "--skip-gradcam", "--xrv-cache", str(Path(self.tmp.name) / "none"),
                "--shard-size", "10"]
        before = {m: np.load(self.work / "masking" / f"main_{m}.npz")["scores"] for m in ("chex",)}
        sh = self.work / "masking" / "shards"
        import shutil
        shutil.rmtree(sh)                                   # start fresh, with small pieces so there is something to pause
        self.assertEqual(run.main(args + ["--max-hours", "0.000001"], load_models_fn=fake_models), 75)
        self.assertEqual(len(list(sh.glob("main_*.npz"))), 1)
        self.assertEqual(run.main(args, load_models_fn=fake_models), 0)
        after = np.load(self.work / "masking" / "main_chex.npz")["scores"]
        np.testing.assert_allclose(before["chex"], after, atol=1e-6)

    def test_masked_scores_move_when_the_heart_is_hidden(self):
        store = na.load_store(self.work / "masking", "chex")
        rows = pd.read_csv(self.work / "masking" / "rows.csv")
        chg = na.per_image_changes({"chex": store}, rows, {"chex": {f: .5 for f in FINDINGS}})
        card = chg[(chg.finding == "cardiomegaly") & (chg.condition == "target_masked") & (chg.fill == "black")]
        side = chg[(chg.finding == "cardiomegaly") & (chg.condition == "corners") & (chg.fill == "black")]
        self.assertGreater(card["dp_abs"].mean(), side["dp_abs"].mean())
        self.assertEqual(len(card), len(rows))

    def test_qc_review_override_changes_the_used_set(self):
        rev = pd.read_csv(self.work / "tables" / "nigeria_qc_review.csv", keep_default_na=False)
        rev.loc[rev["image_id"] == "NG_0001", "manual_decision"] = "drop"
        rev.loc[rev["image_id"] == "NG_0025", "manual_decision"] = "keep"
        p = self.work / "tables" / "review_edit.csv"
        rev.to_csv(p, index=False)
        prep = load_script("step10a_nigeria_prepare")
        work2 = self.work.parent / "work2"
        prep.main(["--data-dir", str(self.data), "--work-dir", str(work2), "--qc-review", str(p)],
                  segment_fn=lambda img: fake_segment(img) if img.mean() > 40 else (np.zeros((64, 64), bool),) * 3,
                  transform=shrink)
        r2 = pd.read_csv(work2 / "tables" / "nigeria_rows.csv", keep_default_na=False).set_index("image_id")
        self.assertFalse(bool(r2.loc["NG_0001", "use_for_masking"]))
        self.assertTrue(bool(r2.loc["NG_0025", "use_for_masking"]))

    def test_manual_masks_replace_the_network(self):
        mask_dir = self.work.parent / "masks"
        mask_dir.mkdir(exist_ok=True)
        yy, xx = np.mgrid[:200, :200] / 200
        lung = (((yy - .45) / .32) ** 2 + (((xx - .3) / .17) ** 2) <= 1) | (((yy - .45) / .32) ** 2 + (((xx - .7) / .17) ** 2) <= 1)
        heart = ((yy - .62) / .16) ** 2 + ((xx - .5) / .16) ** 2 <= 1
        Image.fromarray(lung.astype(np.uint8) * 255).save(mask_dir / "case_blank_lung.png")
        Image.fromarray(heart.astype(np.uint8) * 255).save(mask_dir / "case_blank_heart.png")
        prep = load_script("step10a_nigeria_prepare")
        work3 = self.work.parent / "work3"
        prep.main(["--data-dir", str(self.data), "--work-dir", str(work3), "--mask-dir", str(mask_dir)],
                  segment_fn=lambda img: fake_segment(img), transform=shrink)
        r3 = pd.read_csv(work3 / "tables" / "nigeria_rows.csv", keep_default_na=False)
        self.assertEqual(r3.loc[r3["image_id"] == "NG_0025", "segmentation"].iloc[0], "manual")

    def test_analysis_runs_and_writes_every_table(self):
        # a Grad-CAM file with the same columns the real step writes
        from shortcut_cxr.attribution import attribution_metrics
        from shortcut_cxr.conditions import unpack_regions
        rows = pd.read_csv(self.work / "masking" / "rows.csv")
        regions = np.load(self.work / "cache" / "nigeria_regions_224_packed.npy")
        rng = np.random.default_rng(1)
        frames = []
        for m in ("chex", "pc", "mimic_ch"):
            for f, reg in TARGET_REGION.items():
                regs = unpack_regions(regions[rows["pos"].to_numpy()])
                met = attribution_metrics(rng.random((len(rows), 224, 224)), regs[reg], ~regs["thoracic"])
                frames.append(pd.DataFrame({"model": m, "finding": f, "pos": rows["pos"], "image_id": rows["image_id"],
                                            "patient_id": rows["patient_id"], "view": rows["view"],
                                            "score": 0.5, "flagged": (np.arange(len(rows)) % 2), "output_unit": "x", **met}))
        pd.concat(frames).to_csv(self.work / "results" / "nigeria_gradcam_per_image.csv", index=False)
        nih = os.environ.get("NIH_RESULTS")
        args = ["--work-dir", str(self.work), "--boot", "200"]
        if nih:
            args += ["--nih-results", nih]
        step = load_script("step10c_nigeria_analysis")
        self.assertEqual(step.main(args), 0)
        tdir = self.work / "report" / "tables"
        for name in ("N2_baseline_flag_rates", "N4_masking_probability_change", "N5_paired_tests_holm",
                     "N5b_decision_rule_probability_arm", "N7_no_finding_under_masking", "N8_gradcam_summary",
                     "N9_gradcam_vs_masking", "N11_not_testable_without_labels"):
            self.assertTrue((tdir / f"{name}.csv").exists(), name)
        self.assertTrue((self.work / "report" / "nigeria_tables.xlsx").exists())
        self.assertGreaterEqual(len(list((self.work / "report" / "figures").glob("FN*.png"))), 3)
        base = pd.read_csv(tdir / "N2_baseline_flag_rates.csv")
        self.assertEqual(len(base), 3 * (len(FINDINGS) + 1))   # per model: every finding + no finding
        self.assertTrue(base["flag_rate"].between(0, 1).all())
        dec = pd.read_csv(tdir / "N5b_decision_rule_probability_arm.csv")
        self.assertEqual(len(dec), 12 * len(FINDINGS))        # 3 models x findings x 4 conditions
        if nih:
            self.assertTrue(base["nih_flag_rate"].notna().all())
            self.assertIn("same_probability_arm_as_nih", dec.columns)
        # nothing in the report folder carries original file names
        for f in (self.work / "report").rglob("*.csv"):
            self.assertNotIn("case_", f.read_text(), f.name)
        # rerunning with the same seed gives identical tables
        before = (tdir / "N4_masking_probability_change.csv").read_text()
        step.main(args)
        self.assertEqual(before, (tdir / "N4_masking_probability_change.csv").read_text())

    def test_labeled_analysis_runs_on_synthetic_labels(self):
        w = self.work
        preds = pd.read_csv(w / "predictions" / "nigeria_chex_baseline.csv")
        key = pd.read_csv(w / "private" / "key.csv")
        rng = np.random.default_rng(5)
        lab = pd.DataFrame({"file": key["original_file"]})
        for f in ("pneumonia", "consolidation", "cardiomegaly", "effusion"):
            lab[f] = (rng.random(len(lab)) < 0.4).astype(int)
        lab.loc[0, "cardiomegaly"] = np.nan                      # an unknown label must just be left out
        lab = add_extra_findings(lab)
        p = w / "labels.csv"
        lab.to_csv(p, index=False)
        step = load_script("step10d_nigeria_labeled")
        nih = os.environ.get("NIH_RESULTS")
        args = ["--labels", str(p), "--work-dir", str(w), "--boot", "100", "--min-per-class", "4"]
        if nih:
            args += ["--nih-results", nih]
        self.assertEqual(step.main(args), 0)
        t = w / "report" / "tables"
        l2 = pd.read_csv(t / "L2_discrimination_and_operating_point.csv")
        self.assertEqual(len(l2), 3 * len(FINDINGS))
        self.assertTrue(l2["auroc"].between(0, 1).all())
        self.assertEqual(int(l2[l2.finding == "cardiomegaly"]["n_labeled"].iloc[0]), 24)
        dec = pd.read_csv(t / "L4_decision_rule_full.csv")
        self.assertEqual(len(dec), 12 * len(FINDINGS))
        self.assertTrue(dec["auroc_arm_evaluated"].all())
        l3 = pd.read_csv(t / "L3_paired_tests_with_auroc.csv")
        # delta-AUROC is base minus masked: check one row against a direct computation
        from shortcut_cxr.metrics import auc_weighted
        r = l3[(l3.model == "chex") & (l3.finding == "pleural_effusion") & (l3.condition == "target_masked")].iloc[0]
        self.assertAlmostEqual(r["delta_auroc"], r["auroc_base"] - r["auroc_masked"], places=9)
        self.assertNotIn("case_", (t / "L2_discrimination_and_operating_point.csv").read_text())
        self.assertNotIn("case_", (w / "tables" / "nigeria_labels_pseudonymised.csv").read_text())


    def test_enriched_labels_and_alternative_dataset(self):
        """VinDr route: other dataset settings via STEP10_DATASET, per-image labels, calibration left empty."""
        w = self.work
        key = pd.read_csv(w / "private" / "key.csv")
        rng = np.random.default_rng(9)
        lab = pd.DataFrame({"file": key["original_file"].map(lambda f: Path(f).name)})
        lab["pneumonia_consolidation"] = (rng.random(len(lab)) < 0.4).astype(int)
        lab["cardiomegaly"] = (rng.random(len(lab)) < 0.4).astype(int)
        lab["pleural_effusion"] = (rng.random(len(lab)) < 0.4).astype(int)
        lab = add_extra_findings(lab)
        p = w / "labels_enriched.csv"
        lab.to_csv(p, index=False)
        old = os.environ.get("STEP10_DATASET"), os.environ.get("STEP10_SITE")
        os.environ["STEP10_DATASET"] = "vindr_kaggle"
        try:
            step = load_script("step10d_nigeria_labeled")
            self.assertEqual(step.main(["--labels", str(p), "--work-dir", str(w), "--boot", "100", "--min-per-class", "4",
                                        "--enriched"]), 0)
        finally:
            for k, v in zip(("STEP10_DATASET", "STEP10_SITE"), old):
                os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        l2 = pd.read_csv(w / "report" / "tables" / "L2_discrimination_and_operating_point.csv")
        self.assertTrue(l2["ece"].isna().all() and l2["brier"].isna().all())
        self.assertTrue(l2["design"].str.contains("enriched").all())
        self.assertTrue(l2["auroc"].between(0, 1).all())


class VinDrKaggleLabelTests(unittest.TestCase):
    def test_majority_rule_mapping_and_sample(self):
        with tempfile.TemporaryDirectory() as td:
            t = Path(td)
            (t / "train").mkdir()
            rows = []
            for i in range(40):
                iid = f"img{i:03d}"
                (t / "train" / f"{iid}.dicom").write_bytes(b"x")
                for r in ("R1", "R2", "R3"):
                    cls = []
                    if i % 4 == 0:
                        cls.append("Cardiomegaly")
                    if i == 7 and r == "R1":
                        cls.append("Consolidation")          # 1 of 3 radiologists: NOT positive
                    if i in (8, 9):
                        cls.append("Consolidation")
                    for c in cls or ["No finding"]:
                        rows.append(dict(image_id=iid, class_name=c, class_id=0, rad_id=r))
            pd.DataFrame(rows).to_csv(t / "train.csv", index=False)
            mk = load_script("make_vindr_labels_from_kaggle")
            self.assertEqual(mk.main(["--comp-dir", str(t), "--out-dir", str(t / "s"), "--labels", str(t / "l.csv"),
                                      "--n-pos", "4", "--n-neg", "5"]), 0)
            lab = pd.read_csv(t / "l.csv").set_index("file")
            self.assertEqual(lab.loc[["img008.dicom", "img009.dicom"], "pneumonia_consolidation"].tolist(), [1, 1])
            self.assertNotIn("img007.dicom", lab.index[lab["pneumonia_consolidation"] == 1])
            self.assertEqual(len(list((t / "s").iterdir())), len(lab))
            self.assertTrue((lab[["pneumonia_consolidation", "cardiomegaly", "pleural_effusion"]].sum(axis=1) == 0).sum() <= 5)


class FolderLabelFlowTests(unittest.TestCase):
    """Images sorted into one folder per finding -> labels CSV -> prepare -> run -> labeled analysis."""

    def test_folder_flow(self):
        import shutil
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            data = t / "data"
            for folder, n in (("Pneumonia", 8), ("cardiomegaly_cases", 8), ("pleural effusion", 8)):
                (data / folder).mkdir(parents=True)
                for i in range(n):
                    chest_png(data / folder / f"{folder[:3]}_{i}.png", 1000 * (1 + len(folder)) + i)   # fixed seeds: hash() changes per run and could make two folders share an image
            shutil.copy(data / "Pneumonia" / "Pne_0.png", data / "pleural effusion" / "dup_of_pne0.png")
            mk = load_script("make_nigeria_labels_from_folders")
            self.assertEqual(mk.main(["--data-dir", str(data), "--out", str(t / "labels.csv")]), 0)
            lab = pd.read_csv(t / "labels.csv")
            self.assertEqual(len(lab), 25)
            add_extra_findings(lab).to_csv(t / "labels.csv", index=False)
            dup = lab[lab["file"].str.contains("dup_of|Pne_0")]
            self.assertTrue((dup["pneumonia_consolidation"] == 1).all() and (dup["pleural_effusion"] == 1).all())
            one = lab[lab["file"] == "cardiomegaly_cases/car_1.png"].iloc[0]
            self.assertEqual((one["cardiomegaly"], one["pneumonia_consolidation"], one["pleural_effusion"]), (1, 0, 0))
            unk = t / "labels_unknown.csv"
            mk.main(["--data-dir", str(data), "--out", str(unk), "--others", "unknown"])
            self.assertTrue(pd.read_csv(unk)["cardiomegaly"].isna().sum() == 17)
            with self.assertRaises(SystemExit):
                (data / "mystery").mkdir()
                chest_png(data / "mystery" / "m.png", 1)
                mk.main(["--data-dir", str(data), "--out", str(t / "x.csv")])
            shutil.rmtree(data / "mystery")
            work = t / "work"
            load_script("step10a_nigeria_prepare").main(["--data-dir", str(data), "--work-dir", str(work)],
                                                        segment_fn=fake_segment, transform=shrink)
            load_script("step10b_nigeria_run").main(["--work-dir", str(work), "--skip-gradcam", "--xrv-cache",
                                                     str(t / "none")], load_models_fn=fake_models)
            step = load_script("step10d_nigeria_labeled")
            self.assertEqual(step.main(["--labels", str(t / "labels.csv"), "--work-dir", str(work), "--boot", "100",
                                        "--min-per-class", "4"]), 0)
            tabs = work / "report" / "tables"
            l2 = pd.read_csv(tabs / "L2_discrimination_and_operating_point.csv")
            self.assertTrue(l2["ece"].isna().all())               # calibration is meaningless in this design
            self.assertTrue(l2["design"].str.contains("one-vs-rest").all())
            prof = pd.read_csv(tabs / "L6_folder_profile.csv")
            self.assertEqual(len(prof), 3)
            self.assertEqual(int(prof["n_images"].sum()), 25)
            # positives-only analysis (10e) on the same run
            pos_step = load_script("step10e_nigeria_positives")
            self.assertEqual(pos_step.main(["--work-dir", str(work), "--min-pos", "4"]), 0)
            p1 = pd.read_csv(tabs / "P1_sensitivity_positives.csv")
            self.assertEqual(len(p1), 3 * len(FINDINGS))
            self.assertTrue(p1["sensitivity"].between(0, 1).all())
            lab = pd.read_csv(work / "tables" / "nigeria_labels_pseudonymised.csv")
            exp = int(lab["cardiomegaly"].sum())                      # n_positives must equal the folder's own images
            self.assertEqual(int(p1[p1.finding == "cardiomegaly"]["n_positives"].iloc[0]), exp)
            p2 = pd.read_csv(tabs / "P2_masking_on_positives.csv")
            self.assertEqual(len(p2), 12 * len(FINDINGS))
            self.assertTrue(p2["decision"].notna().all())
            self.assertTrue((work / "report" / "figures" / "FP1_sensitivity_positives.png").exists())


if __name__ == "__main__":
    unittest.main()
