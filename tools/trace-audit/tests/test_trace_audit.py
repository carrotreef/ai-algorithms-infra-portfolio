import io
import json
from pathlib import Path
import subprocess
import sys
import unittest

from trace_audit import audit


ROOT = Path(__file__).resolve().parents[1]
CLI = [sys.executable, str(ROOT / "trace_audit.py")]


def run_cli(*args, data=None):
    return subprocess.run(
        [*CLI, *args], input=data, capture_output=True, text=True, check=False
    )


def scan(*events, **kwargs):
    data = "\n".join(json.dumps(event) for event in events).encode()
    return audit(io.BytesIO(data), **kwargs)


def call(ident="a", **changes):
    return {"type": "call", "call_id": ident, "name": "lookup",
            "arguments": {}, **changes}


def result(ident="a", **changes):
    return {"type": "result", "call_id": ident, "result": None, **changes}


class AuditTests(unittest.TestCase):
    def test_interleaved_calls_and_trace_scope(self):
        report = scan(call("a", trace_id="s1"), call("a", trace_id="s2"),
                      result("a", trace_id="s2"), result("a", trace_id="s1"))
        self.assertTrue(report["valid"])
        self.assertEqual(report["counts"]["ordered_pairs"], 2)

    def test_accept_object_or_serialized_object_arguments(self):
        report = scan(call("a", arguments='{"city":"西安"}'), result("a"),
                      call("b"), result("b"))
        self.assertTrue(report["valid"])

    def test_empty_trace_fails(self):
        report = audit(io.BytesIO(b" \n\n"))
        self.assertEqual(report["issue_counts"], {"empty_trace": 1})
        self.assertEqual(report["issues"][0]["line"], 0)

    def test_bad_arguments(self):
        for value in [None, [], 42, "[]", "{bad", '{"x":NaN}', '{"x":1,"x":2}']:
            with self.subTest(value=value):
                report = scan(call(arguments=value), result())
                self.assertEqual(report["issue_counts"], {"invalid_arguments": 1})

    def test_duplicate_and_missing(self):
        report = scan(call(), call(), result("other"))
        self.assertEqual(report["issue_counts"], {
            "duplicate_call": 1, "missing_result": 1, "orphan_result": 1
        })
        first = next(i for i in report["issues"] if i["code"] == "duplicate_call")
        self.assertEqual((first["line"], first["related_line"]), (2, 1))

    def test_result_order_and_duplicate(self):
        report = scan(result(), call(), result())
        self.assertEqual(report["issue_counts"], {
            "duplicate_result": 1, "result_before_call": 1
        })
        self.assertEqual(report["counts"]["ordered_pairs"], 0)

    def test_trace_id_and_call_id_are_distinct(self):
        report = scan(call(trace_id="s1"), result(trace_id="s2"))
        self.assertEqual(report["issue_counts"], {
            "missing_result": 1, "orphan_result": 1
        })

    def test_required_fields(self):
        report = scan(call("", name=None, trace_id=12),
                      {"type": "result", "call_id":"x", "status": "oops"},
                      call("b", trace_id=" "))
        self.assertEqual(report["issue_counts"], {
            "invalid_call_id": 1, "invalid_tool_name": 1, "invalid_trace_id": 1,
            "invalid_result_status": 1, "missing_result_payload": 1,
            "orphan_result": 1
        })

    def test_malformed_json(self):
        content = b'\xff\nnot json\n[]\n{"type":"call","type":"result"}\n{"type":"other"}\n'
        report = audit(io.BytesIO(content))
        self.assertEqual(report["issue_counts"], {
            "invalid_json": 3, "invalid_record": 1, "invalid_type": 1
        })

    def test_truncate_details_preserve_counts(self):
        report = scan(call(), call(), call(), max_issues=1)
        self.assertEqual(report["issue_counts"], {
            "duplicate_call": 2, "missing_result": 1
        })
        self.assertEqual(report["issue_count"], 3)
        self.assertEqual(report["omitted_issues"], 2)

    def test_privacy(self):
        secrets = ("PRIVATE_KEY_abcd", "SECRET_CALL", "SECRET_TRACE", "RESULT_SECRET")
        report = scan(
            call(secrets[1], trace_id=secrets[2], name=secrets[0], arguments=secrets[0]),
            result(secrets[1], trace_id=secrets[2], result=secrets[3]),
        )
        output = json.dumps(report)
        for secret in secrets:
            self.assertNotIn(secret, output)
        self.assertEqual(report["issue_counts"], {"invalid_arguments": 1})

    def test_tool_failure_is_not_structural_failure(self):
        report = scan(call(), result(status="error"))
        self.assertTrue(report["valid"])
        self.assertEqual(report["counts"]["tool_errors"], 1)


class CLITests(unittest.TestCase):
    def test_clean_example(self):
        p = run_cli(str(ROOT / "examples" / "clean.jsonl"))
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(json.loads(p.stdout)["counts"]["ordered_pairs"], 3)

    def test_broken_example(self):
        p = run_cli(str(ROOT / "examples" / "broken.jsonl"), "--format", "text")
        self.assertEqual(p.returncode, 1)
        for code in ["invalid_arguments", "duplicate_call", "missing_result",
                     "orphan_result", "result_before_call", "duplicate_result"]:
            self.assertIn(code, p.stdout)
        self.assertNotIn("demo-1", p.stdout)

    def test_stdin_and_policy_flag(self):
        data = "\n".join(json.dumps(e) for e in [call(), result(status="error")])
        self.assertEqual(run_cli("-", data=data).returncode, 0)
        self.assertEqual(run_cli("-", "--fail-on-tool-error", data=data).returncode, 1)

    def test_unreadable_path(self):
        p = run_cli(str(ROOT / "PRIVATE_NONEXISTENT"))
        self.assertEqual(p.returncode, 2)
        self.assertNotIn("PRIVATE_NONEXISTENT", p.stderr)

    def test_max_issues_validation(self):
        self.assertEqual(run_cli("-", "--max-issues", "-1", data="").returncode, 2)

    def test_zero_detail_limit(self):
        p = run_cli("-", "--max-issues", "0", data="{bad")
        report = json.loads(p.stdout)
        self.assertEqual(p.returncode, 1)
        self.assertEqual(report["issues"], [])
        self.assertEqual(report["omitted_issues"], 1)


if __name__ == "__main__":
    unittest.main()
