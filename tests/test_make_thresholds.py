import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from shortcut_cxr.findings import FINDINGS, load_fixed_thresholds  # noqa: E402

spec = importlib.util.spec_from_file_location("mkthr", ROOT / "scripts" / "make_nih_thresholds.py")
mk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mk)


def record(drop=None):
    t = {f: 0.3 for f in FINDINGS if f != drop}
    return {"thresholds_fixed_on_nih_validation": {m: dict(t) for m in ("chex", "pc", "mimic_ch")},
            "weights": {m: [{"file": f"{m}.pt", "sha256": "ab", "bytes": 1}] for m in ("chex", "pc", "mimic_ch")},
            "seed": 42, "packages": {"numpy": "x"}}


class ThresholdFileTests(unittest.TestCase):
    def test_round_trip_and_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            rr, out = Path(tmp) / "rr.json", Path(tmp) / "t.json"
            rr.write_text(json.dumps(record()))
            self.assertEqual(mk.main(["--run-record", str(rr), "--out", str(out)]), 0)
            ref = load_fixed_thresholds(out)
            self.assertEqual(set(ref["thresholds"]["pc"]), set(FINDINGS))
            self.assertEqual(ref["weights"]["chex"]["file"], "chex.pt")

    def test_missing_finding_stops_with_a_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            rr = Path(tmp) / "rr.json"
            rr.write_text(json.dumps(record(drop=FINDINGS[-1])))
            with self.assertRaises(SystemExit):
                mk.build(json.loads(rr.read_text()))

    def test_loader_rejects_an_old_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "t.json"
            p.write_text(json.dumps({"thresholds": {"pc": {"cardiomegaly": 0.5}}}))
            if len(FINDINGS) > 1:
                with self.assertRaises(SystemExit):
                    load_fixed_thresholds(p)


if __name__ == "__main__":
    unittest.main()
