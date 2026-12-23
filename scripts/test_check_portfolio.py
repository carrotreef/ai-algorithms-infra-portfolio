import unittest
from unittest.mock import patch

import check_portfolio as checks


class CheckerTests(unittest.TestCase):
    def test_missing(self):
        with patch.object(checks.metadata, "version", side_effect=checks.metadata.PackageNotFoundError):
            self.assertEqual(checks.missing(["x"], {"x": "1"}), ["x==1 (found missing)"])

    def test_mismatch(self):
        with patch.object(checks.metadata, "version", return_value="2"):
            self.assertEqual(checks.missing(["x"], {"x": "1"}), ["x==1 (found 2)"])

    def test_no_tests(self):
        with patch.object(checks, "command", return_value="Ran 0 tests in 0s"):
            with self.assertRaises(ValueError):
                checks.suite(".", "empty")

    def test_unexpected_skip(self):
        with patch.object(checks, "command", return_value="test_x ... skipped 'oops'\nRan 1 test in 0s"):
            with self.assertRaises(ValueError):
                checks.suite(".", "partial")


if __name__ == "__main__":
    unittest.main()
