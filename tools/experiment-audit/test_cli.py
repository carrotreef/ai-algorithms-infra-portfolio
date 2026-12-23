"""Exercise the public command in a different working directory."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EX = ROOT / "examples"
GOOD = (EX / "folds.csv").read_text()
OOF = (EX / "oof.csv").read_text()


class CLI(unittest.TestCase):
    def invoke(self, code, manifest=GOOD, oof=None, classes=("cat", "dog"), k=2):
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            cmd = [sys.executable, "-I", ROOT / "scripts/audit.py", "folds.csv", "--folds", str(k)]
            if manifest is not None:
                (cwd / "folds.csv").write_text(manifest, encoding="utf-8")
            if oof is not None:
                (cwd / "pred.csv").write_text(oof, encoding="utf-8")
                cmd += ["--oof", "pred.csv", "--classes", *classes]
            p = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, timeout=10)
            self.assertEqual(p.returncode, code, p.stdout + p.stderr)
            self.assertNotIn("Traceback", p.stderr)
            self.assertNotIn("PRIVATE_ID", p.stdout + p.stderr)
            if code == 2:
                self.assertFalse(p.stdout)
                self.assertIn("error:", p.stderr)
                return
            self.assertFalse(p.stderr)
            result = json.loads(p.stdout)
            self.assertEqual(result["status"], "fail" if code else "pass")
            return result

    def test_unordered(self):
        self.assertEqual(self.invoke(0, oof=OOF)["oof_samples"], 4)

    def test_manifest_only_bom(self):
        self.assertIsNone(self.invoke(0, "\ufeff" + GOOD)["oof_samples"])

    def test_leak(self):
        r = self.invoke(1, (EX / "leak.csv").read_text())
        self.assertEqual(r["example_lines"], {"manifest_group_crosses_folds": [3]})

    def test_bad_folds(self):
        r = self.invoke(1, GOOD.replace(",1\n", ",02\n"))
        self.assertEqual(r["issues"], {"manifest_empty_folds": 1, "manifest_invalid_fold": 2})

    def test_duplicate_manifest(self):
        self.assertIn("manifest_duplicate", self.invoke(1, GOOD + "001,g1,0\n")["issues"])

    def test_coverage(self):
        bad = OOF.replace("004", "PRIVATE_ID") + "001,0,1,0\n"
        r = self.invoke(1, oof=bad)
        self.assertEqual(r["issues"], {"oof_duplicate": 1, "oof_unknown_sample": 1,
                                       "missing_from_oof": 1})
        self.assertEqual(r["example_lines"]["missing_from_oof"], [5])

    def test_fold_alignment(self):
        r = self.invoke(1, oof=OOF.replace("004,1", "004,0"))
        self.assertEqual(r["issues"], {"oof_fold_mismatch": 1})

    def test_probabilities(self):
        for pair, code in [("nan,1", "invalid_probability"), ("inf,0", "invalid_probability"),
                           ("-0.2,1.2", "invalid_probability"), ("0,0", "bad_sum"),
                           ("x,0", "non_numeric")]:
            with self.subTest(pair=pair):
                r = self.invoke(1, oof=OOF.replace("0.25,0.75", pair))
                self.assertEqual(r["issues"], {"oof_" + code: 1})
        self.invoke(0, oof=OOF.replace("0.25,0.75", "0.25,0.7499995"))

    def test_class_contract(self):
        for labels in [("dog", "cat"), ("cat", "cat"), ("cat",)]:
            self.invoke(2, oof=OOF, classes=labels)

    def test_input_errors(self):
        for data in [None, "", GOOD + "a,,1\n", GOOD + '"unterminated', GOOD + "a,b,c,d\n"]:
            self.invoke(2, data)
        self.invoke(2, k=1)

    def test_three_classes(self):
        pred = OOF.replace("p_dog", "p_dog,p_fox").splitlines()
        self.invoke(0, oof="\n".join([pred[0]] + [r + ",0" for r in pred[1:]]),
                    classes=("cat", "dog", "fox"))


if __name__ == "__main__":
    unittest.main()
