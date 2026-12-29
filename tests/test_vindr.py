import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from shortcut_cxr.dicom_io import squash_square, to_uint8  # noqa: E402
from shortcut_cxr.labels_vindr import (  # noqa: E402
    aggregate_radiologists, clean_columns, derive_targets, validate)
import step1b_build_vindr_table as build  # noqa: E402
import inspect_vindr  # noqa: E402

LABELS = ["Pneumonia", "Consolidation", "Cardiomegaly", "Pleural effusion", "No finding"]
from shortcut_cxr.findings import FINDINGS, SPEC  # noqa: E402
EXTRA = [c for f in FINDINGS[3:] for c in SPEC[f]["vindr"]]      # classes added for the six-finding study


def with_extra(df):
    """Add the extra VinDr classes (all absent) so a three-class fixture also fits the six-finding study."""
    for c in EXTRA:
        if c not in df.columns:
            df[c] = 0
    return df


class DicomArrayTests(unittest.TestCase):
    def test_range_dtype_and_monotone_scaling(self):
        a = np.arange(0, 4096, dtype=np.uint16).reshape(64, 64)
        out = to_uint8(a)
        self.assertEqual(out.dtype, np.uint8)
        self.assertEqual((int(out.min()), int(out.max())), (0, 255))
        self.assertTrue((np.diff(out.ravel().astype(int)) >= 0).all())

    def test_monochrome1_is_inverted(self):
        a = np.random.default_rng(0).integers(0, 4000, (50, 50))
        self.assertTrue(np.array_equal(to_uint8(a, "MONOCHROME1"), 255 - to_uint8(a, "MONOCHROME2")))

    def test_slope_and_intercept_are_applied_before_scaling(self):
        a = np.arange(100, dtype=np.float64).reshape(10, 10)
        self.assertTrue(np.array_equal(to_uint8(a, slope=2.0, intercept=-50.0), to_uint8(a * 2.0 - 50.0)))
        self.assertTrue(np.array_equal(to_uint8(a), to_uint8(a * 7.0 + 3.0)))      # a linear change is invisible

    def test_outliers_do_not_squash_the_image(self):
        a = np.random.default_rng(1).normal(2000, 100, (100, 100))
        a[0, 0] = 60000                                       # one hot pixel
        out = to_uint8(a)
        self.assertGreater(int(np.percentile(out, 90)) - int(np.percentile(out, 10)), 80)

    def test_vendor_window_is_ignored_unless_asked_for(self):
        a = np.random.default_rng(2).integers(0, 4000, (40, 40))
        self.assertFalse(np.array_equal(to_uint8(a), to_uint8(a, window=(2000, 500))))
        w = to_uint8(a, window=(2000, 500))
        self.assertEqual(int(w[a <= 1750].max()), 0)
        self.assertEqual(int(w[a >= 2250].min()), 255)

    def test_flat_image_and_bad_shape(self):
        self.assertEqual(int(to_uint8(np.full((8, 8), 7)).max()), 0)
        with self.assertRaises(ValueError):
            to_uint8(np.zeros((4, 4, 3)))

    def test_squash_keeps_no_aspect_ratio(self):
        out = squash_square(np.zeros((300, 200), dtype=np.uint8), 256)
        self.assertEqual(out.shape, (256, 256))


class LabelTests(unittest.TestCase):
    def frame(self, rows):
        return with_extra(pd.DataFrame(rows, columns=["image_id", "rad_id"] + LABELS))

    def test_column_names_are_matched_loosely(self):
        d = pd.DataFrame({"image_id": ["a"], "Pleural_effusion": [1], "pneumonia": [0], "CONSOLIDATION": [0],
                          "Cardiomegaly": [0], "No finding": [0]})
        c = clean_columns(with_extra(d))
        self.assertIn("Pleural effusion", c.columns)

    def test_missing_label_column_is_a_clear_error(self):
        with self.assertRaises(KeyError) as cm:
            clean_columns(pd.DataFrame({"image_id": ["a"], "Pneumonia": [0]}))
        self.assertIn("not found", str(cm.exception))

    def test_majority_of_three_radiologists(self):
        d = self.frame([["i1", "R1", 0, 0, 1, 1, 0], ["i1", "R2", 0, 0, 1, 0, 0], ["i1", "R3", 0, 0, 0, 0, 1],
                        ["i2", "R1", 1, 0, 0, 0, 0], ["i2", "R4", 0, 0, 0, 0, 0], ["i2", "R5", 0, 0, 0, 0, 0]])
        a = aggregate_radiologists(d).set_index("image_id")
        self.assertEqual(int(a.loc["i1", "Cardiomegaly"]), 1)           # 2 of 3
        self.assertEqual(int(a.loc["i1", "Pleural effusion"]), 0)       # 1 of 3
        self.assertEqual(int(a.loc["i2", "Pneumonia"]), 0)              # 1 of 3
        self.assertEqual(int(a.loc["i1", "n_annotators"]), 3)

    def test_single_consensus_row_is_kept_and_two_radiologists_need_both(self):
        d = self.frame([["t1", "R9", 0, 1, 0, 0, 0], ["t2", "R1", 0, 0, 1, 0, 0], ["t2", "R2", 0, 0, 0, 0, 0]])
        a = aggregate_radiologists(d).set_index("image_id")
        self.assertEqual(int(a.loc["t1", "Consolidation"]), 1)
        self.assertEqual(int(a.loc["t2", "Cardiomegaly"]), 0)           # 1 of 2 is not a majority

    def test_targets_follow_the_nih_definitions(self):
        d = pd.DataFrame({"image_id": list("abcde"), "Pneumonia": [1, 0, 0, 0, 0], "Consolidation": [0, 1, 0, 0, 0],
                          "Cardiomegaly": [0, 0, 1, 0, 0], "Pleural effusion": [0, 0, 0, 1, 0], "No finding": [0, 0, 0, 0, 1]})
        t = derive_targets(with_extra(d)).set_index("image_id")
        self.assertEqual(list(t["pneumonia_consolidation"]), [1, 1, 0, 0, 0])
        self.assertEqual(list(t["no_finding"]), [0, 0, 0, 0, 1])
        self.assertEqual(list(t["strict_normal"]), list(t["nih_strict_normal"]))
        self.assertEqual(validate(t.reset_index()), [])

    def test_a_normal_tag_with_a_finding_is_reported(self):
        d = pd.DataFrame({"image_id": ["a"], "Pneumonia": [0], "Consolidation": [0], "Cardiomegaly": [1],
                          "Pleural effusion": [0], "No finding": [1]})
        self.assertTrue(validate(derive_targets(with_extra(d))))


def make_dataset(tmp: Path, ext=".png", n=12):
    root = tmp / "vindr"
    (root / "annotations").mkdir(parents=True)
    (root / "train").mkdir()
    (root / "test").mkdir()
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n):
        iid = f"img{i:03d}"
        folder = "train" if i < n - 4 else "test"
        p = root / folder / f"{iid}{ext}"
        if ext == ".png":
            Image.fromarray(rng.integers(0, 255, (60, 40), dtype=np.uint8)).save(p)
        else:
            p.write_bytes(b"fake")
        lab = [int(i % 5 == 0), int(i % 7 == 0), int(i % 3 == 0), int(i % 4 == 0)]
        normal = int(sum(lab) == 0)
        if folder == "train":
            for r in ("R1", "R2", "R3"):
                rows.append([iid, r] + lab + [normal])
        else:
            rows.append([iid, "R9"] + lab + [normal])
    d = with_extra(pd.DataFrame(rows, columns=["image_id", "rad_id"] + LABELS))
    d[d.rad_id != "R9"].to_csv(root / "annotations" / "image_labels_train.csv", index=False)
    d[d.rad_id == "R9"].drop(columns="rad_id").to_csv(root / "annotations" / "image_labels_test.csv", index=False)
    return root


class BuilderTests(unittest.TestCase):
    def test_table_from_png_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_dataset(Path(tmp))
            t, rep = build.build_table(root)
            self.assertEqual(len(t), 12)
            self.assertEqual(rep["problems"], [])
            self.assertTrue((t["view"] == "PA").all() and (t["split"] == "test").all())
            self.assertEqual(int(t.loc[t.image_id == "img000", "cardiomegaly"].iloc[0]), 1)       # i % 7 == 0
            self.assertEqual(int(t.loc[t.image_id == "img005", "pneumonia_consolidation"].iloc[0]), 1)
            self.assertEqual(t["patient_id"].tolist(), t["image_id"].tolist())

    def test_images_without_labels_and_labels_without_images_are_counted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_dataset(Path(tmp))
            (root / "train" / "img001.png").unlink()
            t, rep = build.build_table(root)
            self.assertEqual(rep["n_labelled"] - rep["n_with_image"], 1)
            self.assertNotIn("img001", set(t.image_id))

    def test_png_conversion_with_an_injected_reader_for_dicom_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_dataset(Path(tmp), ext=".dicom")
            reader = lambda p: np.full((1024, 1024), 77, dtype=np.uint8)           # noqa: E731
            t, rep = build.build_table(root, png_dir=Path(tmp) / "png", reader=reader)
            self.assertEqual(len(t), 12)
            with Image.open(t.image_path.iloc[0]) as im:
                self.assertEqual(im.size, (1024, 1024))
                self.assertEqual(im.mode, "L")
            self.assertEqual(rep["n_conversion_failed"], 0)

    def test_conversion_failures_are_dropped_and_counted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_dataset(Path(tmp), ext=".dicom")
            calls = {"n": 0}

            def flaky(p):
                calls["n"] += 1
                if calls["n"] == 3:
                    raise RuntimeError("cannot decode")
                return np.zeros((1024, 1024), dtype=np.uint8)
            with redirect_stdout(io.StringIO()):
                t, rep = build.build_table(root, png_dir=Path(tmp) / "png", reader=flaky)
            self.assertEqual(rep["n_conversion_failed"], 1)
            self.assertEqual(len(t), 11)

    def test_existing_pngs_are_squashed_to_the_same_grid(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_dataset(Path(tmp), ext=".png")
            t, _ = build.build_table(root, png_dir=Path(tmp) / "png")
            with Image.open(t.image_path.iloc[0]) as im:
                self.assertEqual(im.size, (1024, 1024))

    def test_main_writes_the_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_dataset(Path(tmp))
            with redirect_stdout(io.StringIO()) as out:
                code = build.main(["--dir", str(root), "--work-dir", str(Path(tmp) / "work")])
            self.assertEqual(code, 0)
            t = pd.read_csv(Path(tmp) / "work" / "tables" / "vindr_master.csv")
            self.assertEqual(len(t), 12)
            self.assertIn("ALL CHECKS PASSED", out.getvalue())

    def test_missing_label_files_give_a_clear_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                build.build_table(Path(tmp))


class InspectTests(unittest.TestCase):
    def test_inspection_runs_on_a_small_layout_and_checks_mask_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = make_dataset(Path(tmp))
            mask = Path(tmp) / "mask.csv"
            pd.DataFrame({"ImageID": [f"img{i:03d}.png" for i in range(12)], "Height": 2000, "Width": 2500}).to_csv(mask, index=False)
            with redirect_stdout(io.StringIO()) as out:
                self.assertEqual(inspect_vindr.main(["--dir", str(root), "--chexmask-csv", str(mask)]), 0)
            text = out.getvalue()
            self.assertIn("Images found: 12", text)
            self.assertIn("ignoring extension 12", text)
            self.assertIn("2000, 2500", text)


if __name__ == "__main__":
    unittest.main()
