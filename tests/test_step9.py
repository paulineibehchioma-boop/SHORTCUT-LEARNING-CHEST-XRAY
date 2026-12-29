import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from shortcut_cxr.attribution import summarise_attribution  # noqa: E402
from shortcut_cxr.cache import predict_from_cache  # noqa: E402
from shortcut_cxr.conditions import ok_path  # noqa: E402
from shortcut_cxr.findings import FINDINGS  # noqa: E402
from test_step6 import PATHS, Synthetic, window_model  # noqa: E402

MODELS = ["chex", "pc", "mimic_ch"]


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_study(tmp: Path) -> Path:
    """Synthetic study with known signal windows, then the real Steps 3b, 6, 8 run on it (Grad-CAM is faked)."""
    syn = Synthetic(tmp, n=300, offset=200)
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
                          "view": np.where(np.arange(total) % 3 == 0, "AP", "PA"), "age": 50,
                          **{k: v.astype(int) for k, v in syn.labels.items()}})
    index["no_finding"] = (index[list(syn.labels)].sum(axis=1) == 0).astype(int)
    index["nih_strict_normal"] = index["no_finding"]
    index["image_path"] = "x"
    index.to_csv(work / "tables" / "nih_eval_index.csv", index=False)
    pd.DataFrame({"image_id": ids, "dice_mean": 0.85}).to_csv(work / "tables" / "nih_dice.csv", index=False)
    base = predict_from_cache(np.load(cache / "nih_224_f16.npy"), window_model, PATHS, batch_size=64)
    for m in MODELS:
        pd.concat([index[["image_id", "role"]], base], axis=1).to_csv(work / "predictions" / f"nih_{m}_baseline.csv", index=False)

    assert load(ROOT / "scripts" / "step3b_baseline_metrics.py").main is not None
    import subprocess
    py = sys.executable
    subprocess.run([py, str(ROOT / "scripts" / "step3b_baseline_metrics.py"), "--work-dir", str(work), "--boot", "40"],
                   check=True, capture_output=True)
    run = load(ROOT / "scripts" / "step6_run_masking.py")
    assert run.main(["--weights", *MODELS, "--work-dir", str(work), "--cache-dir", str(cache), "--placements", "2",
                     "--alt-placements", "2", "--alt-images", "80", "--control-placements", "2",
                     "--shard-size", "64", "--batch-size", "32", "--workers", "2"], load_models_fn=lambda w, d: {m: (window_model, PATHS) for m in w}) == 0
    assert load(ROOT / "scripts" / "step6_summarise.py").main(["--weights", *MODELS, "--boot", "40", "--work-dir", str(work)]) == 0

    # fake Grad-CAM table in the real format (Step 7 itself needs torch and the real models)
    rng = np.random.default_rng(0)
    rows = pd.read_csv(work / "masking" / "rows.csv")
    parts = []
    for m in MODELS:
        for f in FINDINGS:
            n = len(rows)
            parts.append(pd.DataFrame({"model": m, "finding": f, "pos": rows["pos"], "image_id": rows["image_id"],
                                       "patient_id": rows["patient_id"], "view": rows["view"], "label": rows[f],
                                       "output_unit": "x", "A_inside": rng.uniform(30, 70, n),
                                       "A_outside": rng.uniform(2, 10, n), "E_target": rng.uniform(1, 4, n),
                                       "E_outside": rng.uniform(0.1, 0.8, n), "target_area": 0.15,
                                       "nonanat_area": 0.45, "cam_zero": False}))
    per = pd.concat(parts, ignore_index=True)
    per.to_csv(work / "results" / "gradcam_per_image.csv", index=False)
    summarise_attribution(per, boot=30, seed=1).to_csv(work / "results" / "gradcam_summary.csv", index=False)
    assert load(ROOT / "scripts" / "step8_statistics.py").main(["--weights", *MODELS, "--work-dir", str(work)]) == 0
    assert load(ROOT / "scripts" / "step8b_view_analysis.py").main(
        ["--weights", *MODELS, "--work-dir", str(work), "--boot", "30"]) == 0
    assert load(ROOT / "scripts" / "step8c_extra_analyses.py").main(
        ["--weights", *MODELS, "--work-dir", str(work), "--boot", "30"]) == 0
    assert load(ROOT / "scripts" / "step5b_cardiothoracic_ratio.py").main(
        ["--weights", *MODELS, "--work-dir", str(work), "--cache-dir", str(work / "cache"), "--boot", "30"]) == 0
    assert load(ROOT / "scripts" / "step9b_run_record.py").main(["--work-dir", str(work)]) == 0
    return work


class ReportEndToEnd(unittest.TestCase):
    def test_one_command_rebuilds_everything(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = build_study(Path(tmp))
            rep = load(ROOT / "scripts" / "step9_report.py")
            self.assertEqual(rep.main(["--work-dir", str(work)]), 0)
            out = work / "report"
            manifest = json.loads((out / "manifest.json").read_text())
            self.assertEqual(manifest["skipped"], [])
            for t in ("T1_analysed_cohort", "T2_baseline_performance", "T3_no_finding_binary", "T4_delta_auroc_black_fill",
                      "T5_probability_change_black_fill", "T6_fill_robustness", "T7_no_finding_under_masking",
                      "T8_gradcam_summary", "T9_paired_tests_holm", "T10_decision_rule",
                      "T11_nonanatomical_vs_area_control", "T12_baseline_auroc_by_view", "T13_view_as_confounder",
                      "T14_masking_by_view", "T15_nonanatomical_vs_control_by_view", "T16_gradcam_by_view",
                      "T17_target_vs_random_by_view", "T18_masking_view_standardised", "T19_fill_robustness",
                      "T20_retained_discrimination", "T21_gradcam_vs_masking", "T22_cardiothoracic_ratio_baseline"):
                self.assertTrue((out / "tables" / f"{t}.csv").exists(), t)
            for f in ("F1_baseline_auroc", "F2_delta_auroc_by_condition", "F3_probability_change_heatmap",
                      "F4_gradcam_enrichment", "F5_no_finding_flip_rate", "F6_fill_robustness", "F7_calibration",
                      "F8_nonanatomical_vs_area_control", "F9_auroc_by_view", "F10_view_signal_in_scores",
                      "F11_nonanatomical_excess_by_view", "F12_target_vs_random_by_view", "F13_fill_robustness",
                      "F14_cardiothoracic_ratio_vs_models", "F15_gradcam_vs_masking"):
                self.assertGreater((out / "figures" / f"{f}.png").stat().st_size, 5000, f)
            self.assertTrue((out / "chapter4_tables.xlsx").exists() and (out / "tables.md").exists())
            t4 = pd.read_csv(out / "tables" / "T4_delta_auroc_black_fill.csv")
            row = t4[(t4.finding == "cardiomegaly") & (t4.condition == "target_masked")].iloc[0]
            self.assertTrue(row["chex"].startswith("+0."), row["chex"])
            t2 = pd.read_csv(out / "tables" / "T2_baseline_performance.csv")
            self.assertNotIn("no_finding (none of 3)", set(t2["finding"]))      # no AUROC for No Finding
            t11 = pd.read_csv(out / "tables" / "T11_nonanatomical_vs_area_control.csv")
            self.assertEqual(len(t11), 3 * len(FINDINGS) * 4)                               # 3 models x 3 findings x 4 conditions
            t10 = pd.read_csv(out / "tables" / "T10_decision_rule.csv")
            self.assertIn("flagged_uncontrolled", t10.columns)
            t3 = pd.read_csv(out / "tables" / "T3_no_finding_binary.csv")
            self.assertTrue((out.parent / "report" / "run_record.json").exists())
            t9b = pd.read_csv(out / "tables" / "T9b_target_vs_random_control.csv")
            self.assertIn("delta_auroc", t9b.columns)
            self.assertIn("balanced_accuracy", t3.columns)
            self.assertIn("all_nf_accuracy", t3.columns)
            self.assertTrue(np.allclose(t3["balanced_accuracy"], (t3["sens"] + t3["spec"]) / 2, atol=2e-3))
            t9 = pd.read_csv(out / "tables" / "T9_paired_tests_holm.csv", dtype=str)
            self.assertFalse((t9["p_dP_holm"] == "0.000").any())

    def test_rebuild_is_identical_and_missing_inputs_are_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = build_study(Path(tmp))
            rep = load(ROOT / "scripts" / "step9_report.py")
            rep.main(["--work-dir", str(work)])
            first = (work / "report" / "tables" / "T4_delta_auroc_black_fill.csv").read_text()
            rep.main(["--work-dir", str(work)])
            self.assertEqual(first, (work / "report" / "tables" / "T4_delta_auroc_black_fill.csv").read_text())
            (work / "results" / "gradcam_per_image.csv").unlink()
            (work / "results" / "gradcam_summary.csv").unlink()
            rep.main(["--work-dir", str(work)])
            skipped = json.loads((work / "report" / "manifest.json").read_text())["skipped"]
            self.assertTrue(any("F4_gradcam" in s for s in skipped) and any("T8_gradcam" in s for s in skipped))


if __name__ == "__main__":
    unittest.main()
