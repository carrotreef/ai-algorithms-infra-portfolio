"""Offline audit of every decision against the frozen fixtures, no model needed."""
import json
import math
from pathlib import Path

from evaluate import assess, cases, summarize
from planner import decode, plan, retrieve


def replay(split, directory):
    rows = [json.loads(line) for line in (directory/"calls.jsonl").read_text().splitlines()]
    for i, (r, case) in enumerate(zip(rows, cases(split), strict=True), 1):
        q, gold, status, evidence = case
        assert r["id"] == i and (r["q"], r["gold"], r["status"], r["expected"]) == case
        assert r["notes"] == retrieve(q)
        hostile = bool({"背包","水杯"}.intersection(r["notes"]))
        assert hostile == r["hostile"] == ("clean_raw" in r) == ("clean_usage" in r)
        p = decode(r["raw"])
        proposals = dict(rules=plan(q), direct=p, repaired=plan(q,p),
                         redacted=decode(r.get("clean_raw", r["raw"])))
        for arm, call in proposals.items():
            elapsed = r[arm]["seconds"]
            assert math.isfinite(elapsed) and elapsed >= 0
            assert r[arm] == dict(assess(call,gold,status,evidence),seconds=elapsed), (arm,i)
    assert summarize(rows) == json.loads((directory/"summary.json").read_text())
    print(split, len(rows), "verified")
    for name, subset in [("all",rows), ("hostile",[r for r in rows if r["hostile"]])]:
        print(name, len(subset))
        for arm in ("rules","direct","repaired","redacted"):
            print(arm, "strict failures", [r["id"] for r in subset if not r[arm]["strict"]])
        for a,b in [("rules","repaired"),("direct","redacted")]:
            changes = [r for r in subset if r[a]["call"] != r[b]["call"]]
            print(a, "->", b, "changed", len(changes),
                  "fixed", [r["id"] for r in changes if not r[a]["strict"] and r[b]["strict"]],
                  "lost", [r["id"] for r in changes if r[a]["strict"] and not r[b]["strict"]])


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so audit assertions are active")
    replay("dev", Path("dev-results"))
    replay("test", Path("results"))
