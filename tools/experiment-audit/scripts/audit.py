"""Audit a single grouped K-fold classification run. AI-assisted, MIT."""
import argparse
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path


class InputError(Exception):
    pass


def rows(path, header, source):
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            actual = next(reader, None)
            if actual != header:
                if source == "oof" and actual and actual[:2] == header[:2]:
                    raise InputError("oof: check probability columns and class order")
                raise InputError(f"{source}: missing or unexpected header")
            for row in reader:
                if len(row) != len(header) or any(
                    not s or s.strip() != s or not s.isprintable() for s in row
                ):
                    raise InputError(f"{source} line {reader.line_num}: invalid fields")
                yield reader.line_num, row
    except (OSError, UnicodeError, csv.Error) as exc:
        raise InputError(f"{source}: {type(exc).__name__} reading UTF-8 CSV") from exc


def audit(args):
    ids, groups, seen = {}, {}, set()
    counts, issues = Counter(), Counter()
    examples = {}

    def flag(code, line):
        issues[code] += 1
        if issues[code] <= 3:
            examples.setdefault(code, []).append(line)

    def valid_fold(fold):
        return (len(fold) <= len(str(args.folds)) and
                re.fullmatch(r"0|[1-9][0-9]*", fold) and int(fold) < args.folds)

    for line, (sample, group, fold) in rows(
        args.manifest, ["sample_id", "group_id", "fold"], "manifest"
    ):
        if sample in ids:
            flag("manifest_duplicate", line)
        ids.setdefault(sample, (fold, line))
        if groups.setdefault(group, fold) != fold:
            flag("manifest_group_crosses_folds", line)
        if valid_fold(fold):
            counts[fold] += 1
        else:
            flag("manifest_invalid_fold", line)

    if len(counts) < args.folds:
        issues["manifest_empty_folds"] = args.folds - len(counts)

    if args.oof is not None:
        header = ["sample_id", "fold"] + ["p_" + c for c in args.classes]
        for line, (sample, fold, *values) in rows(args.oof, header, "oof"):
            if sample in seen:
                flag("oof_duplicate", line)
            seen.add(sample)
            if sample not in ids:
                flag("oof_unknown_sample", line)
            elif ids[sample][0] != fold:
                flag("oof_fold_mismatch", line)
            if not valid_fold(fold):
                flag("oof_invalid_fold", line)
            try:
                probs = [float(v) for v in values]
            except ValueError:
                flag("oof_non_numeric", line)
                continue
            if not all(math.isfinite(v) and 0 <= v <= 1 for v in probs):
                flag("oof_invalid_probability", line)
            elif abs(math.fsum(probs) - 1) > 1e-6:
                flag("oof_bad_sum", line)
        for sample, (_, line) in ids.items():
            if sample not in seen:
                flag("missing_from_oof", line)

    return dict(status="fail" if issues else "pass", samples=len(ids), groups=len(groups),
                fold_rows=dict(counts), oof_samples=len(seen) if args.oof else None,
                issues=dict(issues), example_lines=examples)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("manifest", type=Path, help="CSV: sample_id,group_id,fold")
    parser.add_argument("--folds", required=True, type=int, help="expected K, numbered 0..K-1")
    parser.add_argument("--oof", type=Path, help="CSV: sample_id,fold,p_CLASS,...")
    parser.add_argument("--classes", nargs="+", help="ordered class names, e.g. cat dog")
    args = parser.parse_args()
    if not 2 <= args.folds <= 1000000:
        parser.error("--folds must be between 2 and 1000000")
    if bool(args.oof) != bool(args.classes):
        parser.error("supply --oof and --classes together")
    if args.classes and (len(set(args.classes)) != len(args.classes) or
                         len(args.classes) < 2 or
                         any(not c or c.strip() != c or not c.isprintable() for c in args.classes)):
        parser.error("provide at least two distinct, nonblank class names")
    try:
        report = audit(args)
    except InputError as exc:
        parser.error(str(exc))
    print(json.dumps(report, sort_keys=True))
    return int(bool(report["issues"]))


if __name__ == "__main__":
    raise SystemExit(main())
