"""Local, payload-free integrity reports for normalized tool-call JSONL."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import sys
from typing import BinaryIO


VERSION = "0.1.0"


def _unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate JSON key")
        obj[key] = value
    return obj


def _reject_constant(_value):
    raise ValueError("nonstandard JSON constant")


def _loads(text):
    return json.loads(
        text, object_pairs_hook=_unique_object,
        parse_constant=_reject_constant,
    )


def _nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def audit(stream: BinaryIO, *, max_issues: int = 100) -> dict:
    """Stream JSONL and return counts and line numbers, never input strings."""
    if max_issues < 0:
        raise ValueError("max_issues must be nonnegative")

    calls: dict[tuple[str, str], int] = {}
    results: dict[tuple[str, str], int] = {}
    events = Counter()
    issue_counts = Counter()
    issues = []

    def add(code: str, line: int, related_line: int | None = None):
        issue_counts[code] += 1
        if len(issues) < max_issues:
            item = {"code": code, "line": line}
            if related_line is not None:
                item["related_line"] = related_line
            issues.append(item)

    for number, raw in enumerate(stream, start=1):
        events["lines"] += 1
        if not raw.strip():
            events["blank_lines"] += 1
            continue
        events["records"] += 1
        try:
            row = _loads(raw.decode("utf-8"))
        except (UnicodeError, ValueError, RecursionError):
            add("invalid_json", number)
            continue
        if not isinstance(row, dict):
            add("invalid_record", number)
            continue
        kind = row.get("type")
        if kind not in ("call", "result"):
            add("invalid_type", number)
            continue

        events["calls" if kind == "call" else "results"] += 1
        trace = row.get("trace_id", "")
        call_id = row.get("call_id")
        key = None
        if not _nonempty(call_id):
            add("invalid_call_id", number)
        elif "trace_id" in row and not _nonempty(trace):
            add("invalid_trace_id", number)
        else:
            key = (trace, call_id)

        if kind == "call":
            if not _nonempty(row.get("name")):
                add("invalid_tool_name", number)
            arguments = row.get("arguments")
            if isinstance(arguments, str):
                try:
                    arguments = _loads(arguments)
                except (ValueError, RecursionError):
                    arguments = None
            if not isinstance(arguments, dict):
                add("invalid_arguments", number)
            if key is not None:
                if key in calls:
                    add("duplicate_call", number, calls[key])
                else:
                    calls[key] = number
        else:
            if "result" not in row:
                add("missing_result_payload", number)
            status = row.get("status", "ok")
            if status not in ("ok", "error"):
                add("invalid_result_status", number)
            elif status == "error":
                events["tool_errors"] += 1
            if key is not None:
                if key in results:
                    add("duplicate_result", number, results[key])
                else:
                    results[key] = number

    if events["records"] == 0:
        add("empty_trace", 0)

    for key, line in calls.items():
        if key not in results:
            add("missing_result", line)
    for key, line in results.items():
        if key not in calls:
            add("orphan_result", line)
        elif line < calls[key]:
            add("result_before_call", line, calls[key])

    paired = calls.keys() & results.keys()
    in_order = sum(calls[key] < results[key] for key in paired)
    total_issues = sum(issue_counts.values())
    return {
        "schema_version": 1,
        "valid": total_issues == 0,
        "counts": {
            name: events[name] for name in
            ("lines", "blank_lines", "records", "calls", "results", "tool_errors")
        } | {
            "unique_calls": len(calls),
            "unique_results": len(results),
            "paired_ids": len(paired),
            "ordered_pairs": in_order,
        },
        "issue_count": total_issues,
        "issue_counts": dict(sorted(issue_counts.items())),
        "issues": sorted(issues, key=lambda item: (item["line"], item["code"])),
        "omitted_issues": total_issues - len(issues),
    }


def _text(report: dict) -> str:
    counts = report["counts"]
    lines = [
        ("PASS" if report["valid"] else "FAIL") +
        f" | {counts['records']} records | {counts['ordered_pairs']} ordered pairs"
        f" | {counts['tool_errors']} tool errors | {report['issue_count']} issues",
    ]
    for item in report["issues"]:
        suffix = (
            f" (related line {item['related_line']})"
            if "related_line" in item else ""
        )
        lines.append(f"line {item['line']}: {item['code']}{suffix}")
    if report["omitted_issues"]:
        lines.append(f"... {report['omitted_issues']} details omitted")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", help="UTF-8 JSONL path, or - for stdin")
    parser.add_argument("--format", choices=("json", "text"), default="json")
    parser.add_argument("--max-issues", type=int, default=100, metavar="N",
                        help="maximum issue details; totals remain exact")
    parser.add_argument("--fail-on-tool-error", action="store_true",
                        help="also fail CI on status=error")
    parser.add_argument("--version", action="version", version=VERSION)
    args = parser.parse_args(argv)
    if args.max_issues < 0:
        parser.error("--max-issues must be nonnegative")
    try:
        if args.trace == "-":
            report = audit(sys.stdin.buffer, max_issues=args.max_issues)
        else:
            with open(args.trace, "rb") as source:
                report = audit(source, max_issues=args.max_issues)
    except OSError:
        # Avoid revealing source file paths in output.
        print("trace-audit: unable to read input", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2) if args.format == "json" else _text(report))
    return int(
        not report["valid"]
        or (args.fail_on_tool_error and report["counts"]["tool_errors"] > 0)
    )


if __name__ == "__main__":
    raise SystemExit(main())
