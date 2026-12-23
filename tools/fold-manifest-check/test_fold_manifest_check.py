import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parent / "fold_manifest_check.py"
DATA = [["id", "group", "text"], ["01", "a", "hello"], ["02", "a", "world"],
        ["03", "b", "third"], ["04", "c", "fourth"]]
MANIFEST = [["id", "group", "fold"], ["01", "a", "0"], ["02", "a", "0"],
            ["03", "b", "1"], ["04", "c", "1"]]


class CLI(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.data, self.manifest, self.lock = [self.root / n for n in
                                                ("data.csv", "manifest.csv", "lock.json")]
        self.write(self.data, DATA)
        self.write(self.manifest, MANIFEST)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, path, rows):
        with path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(rows)

    def run_cli(self, command="seal", *, expected=0, extra=()):
        p = subprocess.run([sys.executable, str(SCRIPT), command, "--data", str(self.data),
                            "--manifest", str(self.manifest), "--folds", "2",
                            "--lock", str(self.lock), *extra], capture_output=True, text=True)
        self.assertEqual(expected, p.returncode, p.stderr)
        return json.loads(p.stdout) if not expected else p.stderr

    def test_seal_verify(self):
        report = self.run_cli()
        self.assertEqual(report, self.run_cli("verify"))
        self.assertEqual([2, 2], report["fold_rows"])
        self.assertEqual([1, 2], report["fold_groups"])

    def test_order_independent(self):
        report = self.run_cli()
        self.write(self.data, [DATA[0][::-1]] + [r[::-1] for r in DATA[:0:-1]])
        self.write(self.manifest, [MANIFEST[0][::-1]] + [r[::-1] for r in MANIFEST[:0:-1]])
        self.assertEqual(report, self.run_cli("verify"))

    def test_content_change(self):
        self.run_cli()
        rows = [r[:] for r in DATA]; rows[1][-1] = "sensitive-change"
        self.write(self.data, rows)
        msg = self.run_cli("verify", expected=1)
        self.assertIn("data_sha256", msg)
        self.assertNotIn("sensitive-change", msg)

    def test_fold_reassigned(self):
        self.run_cli()
        rows = [r[:] for r in MANIFEST]
        for r in rows[1:]:
            r[-1] = str(1-int(r[-1]))
        self.write(self.manifest, rows)
        self.assertIn("manifest_sha256", self.run_cli("verify", expected=1))

    def test_leakage(self):
        rows = [r[:] for r in MANIFEST]; rows[2][-1] = "1"
        self.write(self.manifest, rows)
        self.assertIn("group leakage", self.run_cli(expected=1))

    def test_missing_id(self):
        self.write(self.manifest, MANIFEST[:-1])
        self.assertIn("1 absent", self.run_cli(expected=1))

    def test_extra_id(self):
        self.write(self.manifest, MANIFEST + [["99", "c", "1"]])
        self.assertIn("1 unexpected", self.run_cli(expected=1))

    def test_duplicate_manifest_id(self):
        self.write(self.manifest, MANIFEST + [MANIFEST[1]])
        self.assertIn("duplicate ID", self.run_cli(expected=1))

    def test_duplicate_source_id(self):
        self.write(self.data, DATA + [DATA[1]])
        self.assertIn("duplicate ID", self.run_cli(expected=1))

    def test_group_mismatch(self):
        rows = [r[:] for r in MANIFEST]; rows[1][1] = "b"
        self.write(self.manifest, rows)
        self.assertIn("group differs", self.run_cli(expected=1))

    def test_empty_fold(self):
        self.write(self.manifest, [MANIFEST[0]] + [r[:2]+["0"] for r in MANIFEST[1:]])
        self.assertIn("empty", self.run_cli(expected=1))

    def test_invalid_fold(self):
        rows = [r[:] for r in MANIFEST]; rows[2][-1] = "00"
        self.write(self.manifest, rows)
        self.assertIn("canonical integer", self.run_cli(expected=1))

    def test_duplicate_header(self):
        self.write(self.data, [["id", "group", "group"]] + DATA[1:])
        self.assertIn("duplicate CSV headers", self.run_cli(expected=1))

    def test_bad_row(self):
        self.write(self.data, DATA + [["extra", "z"]])
        self.assertIn("malformed CSV record", self.run_cli(expected=1))

    def test_lock_never_overwritten(self):
        self.run_cli()
        before = self.lock.read_bytes()
        self.run_cli(expected=2)
        self.assertEqual(before, self.lock.read_bytes())

    def test_tampered_lock(self):
        old = self.run_cli()
        old["folds"] = True
        self.lock.write_text(json.dumps(old), encoding="utf-8")
        self.assertIn("folds", self.run_cli("verify", expected=1))

    def test_blank_id(self):
        rows = [r[:] for r in DATA]; rows[1][0] = " "
        self.write(self.data, rows)
        self.assertIn("blank ID", self.run_cli(expected=1))

    def test_extra_manifest_columns(self):
        self.write(self.manifest, [MANIFEST[0]+["note"]]+[r+["secret"] for r in MANIFEST[1:]])
        self.assertIn("exactly", self.run_cli(expected=1))

    def test_unicode_and_embedded_newline(self):
        rows = [r[:] for r in DATA]; rows[1][2] = "你好\n\"x\""
        self.write(self.data, rows)
        self.assertEqual(self.run_cli(), self.run_cli("verify"))

if __name__ == "__main__":
    unittest.main()
