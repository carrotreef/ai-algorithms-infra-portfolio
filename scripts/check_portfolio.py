"""Offline portfolio checks. Run each project in its own interpreter."""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = [sys.executable, "-B"]
BASE = ("numpy", "scikit-learn")
VISION = (*BASE, "Pillow")
AGENT = ("jsonschema",)
SUITES = [
    (".", "test_portfolio", BASE),
    ("vlm-alignment", "test_evaluate", VISION),
    ("clip-anomaly", "test_benchmark", VISION),
    ("industrial-ad", "test_evaluate", (*VISION, "onnxruntime", "scipy")),
    ("commerce-agent", "test_agent", (*AGENT, "mcp")),
    ("commerce-agent/p1", "test_eval", AGENT),
    ("commerce-agent/p2", "test_eval", ()),
]


def pins(root):
    versions = {"scipy": "1.17.0"}  # industrial-ad/README.md
    for folder in (".", "vlm-alignment", "commerce-agent"):
        for line in (root / folder / "requirements.txt").read_text().splitlines():
            line = line.partition("#")[0].strip()
            if line:
                name, value = line.split("==")
                if versions.setdefault(name, value) != value:
                    raise ValueError(f"Conflicting requirements for {name}")
    return versions


def missing(deps, versions):
    problems = []
    for name in deps:
        try:
            found = metadata.version(name)
        except metadata.PackageNotFoundError:
            found = "missing"
        if found != versions[name]:
            problems.append(f"{name}=={versions[name]} (found {found})")
    return problems


def navigation(root):
    docs = [root / d / "README.md" for d, _, _ in SUITES]
    docs.extend(root / "collective-comm" / d / "README.md" for d in (".", "process-tree"))
    index = docs[0].read_text()
    for doc in docs:
        if doc != docs[0] and f"]({doc.relative_to(root).as_posix()})" not in index:
            raise ValueError(f"Missing index link to {doc}")
        for dest in re.findall(r"\]\(([^)\s]+)\)", doc.read_text()):
            target = dest.split("#")[0]
            if target and ":" not in target and not (doc.parent / target).exists():
                raise ValueError(f"{doc.name} in {doc.parent}: broken link {dest}")


def command(folder, args):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", HF_HUB_OFFLINE="1")
    env.pop("PYTHONOPTIMIZE", None)
    result = subprocess.run(args, cwd=ROOT / folder, env=env, timeout=45,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if result.returncode:
        raise ValueError(result.stdout[-2500:] or f"exit {result.returncode}")
    return result.stdout


def suite(folder, module):
    output = command(folder, [*PY, "-m", "unittest", "-v", module])
    count = re.search(r"Ran (\d+) tests? in", output)
    if not count or not int(count[1]):
        raise ValueError("No tests ran")
    skips = [line for line in output.splitlines() if "... skipped " in line]
    if skips and not (folder == "vlm-alignment" and len(skips) == 1
                      and skips[0].startswith("test_fashion_source ")):
        raise ValueError(str(skips))
    return f"{int(count[1])-len(skips)} passed" + "".join(f" | SKIP {s}" for s in skips)


def report(tmp):
    out = tmp / "report.json"
    command("commerce-agent/p1", [*PY, "report.py", "results/calls.jsonl", "--out", out])
    saved = ROOT / "commerce-agent/p1/results/family_report.json"
    if json.loads(out.read_text()) != json.loads(saved.read_text()):
        raise ValueError("P1 report differs")


def tree(tmp):
    folder = "collective-comm/process-tree"
    code = ("from run import summarize, Path; import sys; "
            "summarize(Path('results/samples.csv.gz'), Path(sys.argv[1]), 3)")
    command(folder, [*PY, "-c", code, tmp])
    if (tmp / "summary.csv").read_text() != (ROOT / folder / "results/summary.csv").read_text():
        raise ValueError("Tree summary differs")


def ring(tmp):
    exe = tmp / "ring"
    command("collective-comm", ["g++", "-std=c++17", "-O2", "-pthread",
                                "ring_allreduce.cpp", "-o", exe])
    return command("collective-comm", [exe, "--self-test"]).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true", help="fail on unavailable suites")
    args = parser.parse_args()
    versions = pins(ROOT)
    failed = skipped = 0

    def check(name, fn, *params, problems=()):
        nonlocal failed, skipped
        if problems:
            print("SKIP", name, ", ".join(problems))
            skipped += 1
            return
        try:
            print("PASS", name, fn(*params) or "")
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            print("FAIL", name, exc)
            failed += 1

    check("README links", navigation, ROOT)
    for folder, module, deps in SUITES:
        check(folder, suite, folder, module, problems=missing(deps, versions))
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        check("P1 report", report, tmp, problems=missing(AGENT, versions))
        check("P2 replay", command_replay)
        check("tree summary", tree, tmp)
        check("ring", ring, tmp, problems=[] if shutil.which("g++") else ["g++ missing"])
    print(f"{failed} failed, {skipped} unavailable checks (optional data excluded)")
    return int(bool(failed or (args.strict and skipped)))


def command_replay():
    command("commerce-agent/p2", [*PY, "replay.py"])


if __name__ == "__main__":
    sys.exit(main())
