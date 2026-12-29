import importlib.util
import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
from shortcut_cxr import models_xrv  # noqa: E402
from test_six_findings import CHEX_LIKE, PC_LIKE  # noqa: E402

spec = importlib.util.spec_from_file_location("preflight", ROOT / "scripts" / "preflight_models.py")
pf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pf)


def fake_factory(lists, nan_for=None):
    def make(weights, device="cpu"):
        paths = lists[weights]

        def fn(x):
            out = np.full((len(x), len(paths)), 0.3, dtype=np.float32)
            if nan_for and nan_for[0] == weights:
                out[:, paths.index(nan_for[1])] = np.nan
            return out
        return fn, paths
    return make


class PreflightTests(unittest.TestCase):
    def run_pf(self, lists, **kw):
        real = models_xrv.make_torch_predict_fn
        models_xrv.make_torch_predict_fn = fake_factory(lists, **kw)
        try:
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = pf.main(["--weights", *lists])
            return code, buf.getvalue()
        finally:
            models_xrv.make_torch_predict_fn = real

    def test_real_output_lists_pass(self):
        code, text = self.run_pf({"chex": CHEX_LIKE, "pc": PC_LIKE, "mimic_ch": CHEX_LIKE})
        self.assertEqual(code, 0, text)
        self.assertIn("ALL OK", text)

    def test_missing_required_output_is_reported(self):
        code, text = self.run_pf({"chex": [p for p in CHEX_LIKE if p != "Effusion"], "pc": PC_LIKE})
        self.assertEqual(code, 1)
        self.assertIn("PROBLEMS", text)

    def test_empty_output_is_reported(self):
        code, text = self.run_pf({"pc": PC_LIKE}, nan_for=("pc", "Cardiomegaly"))
        self.assertEqual(code, 1)


if __name__ == "__main__":
    unittest.main()
