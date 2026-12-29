import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shortcut_cxr.config import EnvironmentNotAllowed, load_config  # noqa: E402
from shortcut_cxr.env import build_manifest, set_seed, write_manifest  # noqa: E402


class Step0Tests(unittest.TestCase):
    def test_same_seed_same_numbers(self):
        set_seed(123)
        a = [random.random() for _ in range(5)]
        set_seed(123)
        b = [random.random() for _ in range(5)]
        self.assertEqual(a, b)

    def test_different_seed_different_numbers(self):
        set_seed(1)
        a = random.random()
        set_seed(2)
        b = random.random()
        self.assertNotEqual(a, b)

    def test_numpy_seeding(self):
        import numpy as np
        set_seed(7)
        a = np.random.rand(4)
        set_seed(7)
        b = np.random.rand(4)
        self.assertTrue((a == b).all())

    def test_config_has_four_targets(self):
        cfg = load_config(ROOT, environment="local")
        self.assertEqual(cfg["targets"], [
            "pneumonia_consolidation", "cardiomegaly", "pleural_effusion", "no_finding"])

    def test_paths_resolve_per_environment(self):
        local = load_config(ROOT, environment="local")
        kaggle = load_config(ROOT, environment="kaggle")
        self.assertEqual(kaggle["paths"]["work_dir"], "/kaggle/working")
        self.assertTrue(local["paths"]["work_dir"].endswith("outputs"))

    def test_guard_blocks_nigerian_data_on_kaggle(self):
        with self.assertRaises(EnvironmentNotAllowed):
            load_config(ROOT, dataset="nigerian_local", environment="kaggle")

    def test_guard_allows_nigerian_data_locally(self):
        cfg = load_config(ROOT, dataset="nigerian_local", environment="local")
        self.assertEqual(cfg["dataset"]["name"], "nigerian_local")

    def test_guard_allows_public_data_on_kaggle(self):
        cfg = load_config(ROOT, dataset="nih_cxr14", environment="kaggle")
        self.assertEqual(cfg["dataset"]["name"], "nih_cxr14")

    def test_manifest_is_written_and_complete(self):
        cfg = load_config(ROOT, dataset="nih_cxr14", environment="local")
        manifest = build_manifest(cfg, set_seed(42), ROOT)
        with tempfile.TemporaryDirectory() as tmp:
            path = write_manifest(manifest, Path(tmp))
            saved = json.loads(path.read_text(encoding="utf-8"))
        for key in ["python", "packages", "gpu", "seed", "targets", "environment"]:
            self.assertIn(key, saved)


if __name__ == "__main__":
    unittest.main()
