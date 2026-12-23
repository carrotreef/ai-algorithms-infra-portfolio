#!/usr/bin/env python3
"""Seal and verify group-aware cross-validation folds (Python 3.9+)."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

VERSION = 1


class AuditError(Exception):
    """An input violates the fold manifest contract."""


def require(ok, message):
    if not ok:
        raise AuditError(message)


def read_rows(path, required):
    """Read exact strings, reject malformed rows and duplicate/blank headers."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, strict=True)
        headers = next(reader, [])
        require(bool(headers) and len(set(headers)) == len(headers)
                and all(h.strip() for h in headers), "empty or duplicate CSV headers")
        require(set(required) <= set(headers), "required CSV column missing")
        rows = []
        for line, fields in enumerate(reader, 2):
            require(len(fields) == len(headers), f"malformed CSV record {line}")
            rows.append(dict(zip(headers, fields)))
        require(bool(rows), "empty CSV")
    return headers, rows


def by_id(rows, id_col, group_col):
    result = {}
    for row in rows:
        key = row[id_col]
        require(bool(key.strip()) and bool(row[group_col].strip()),
                "blank ID or group")
        require(key not in result, "duplicate ID")
        result[key] = row
    return result


def fingerprint(records):
    """Hash canonical JSON lines: sequence and field boundaries are unambiguous."""
    h = hashlib.sha256()
    for value in records:
        h.update(json.dumps(value, ensure_ascii=False, separators=(",", ":"),
                            allow_nan=False).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def audit(data, manifest, folds, id_col, group_col, fold_col):
    require(2 <= folds <= 1000, "fold count must be between 2 and 1000")
    require(len({id_col, group_col, fold_col}) == 3,
            "ID, group and fold columns must be distinct")
    headers, drows = read_rows(data, [id_col, group_col])
    mh, mrows = read_rows(manifest, [id_col, group_col, fold_col])
    require(set(mh) == {id_col, group_col, fold_col},
            "manifest must contain exactly the ID, group and fold columns")
    source, mapping = by_id(drows, id_col, group_col), by_id(mrows, id_col, group_col)
    missing, extra = len(source.keys()-mapping.keys()), len(mapping.keys()-source.keys())
    require(missing == extra == 0,
            f"ID coverage mismatch: {missing} absent, {extra} unexpected")
    groups = {}
    sizes = [0] * folds
    group_sizes = [0] * folds
    records = []
    valid = {str(i): i for i in range(folds)}
    for key in sorted(source):
        row, m = source[key], mapping[key]
        group = m[group_col]
        require(group == row[group_col], "group differs between data and manifest")
        val = m[fold_col]
        require(val in valid, "fold is not a canonical integer in the expected range")
        fold = valid[val]
        if group not in groups:
            groups[group] = fold
            group_sizes[fold] += 1
        require(groups[group] == fold, "group leakage: same group appears in multiple folds")
        sizes[fold] += 1
        records.append([key, group, fold])
    require(all(sizes), "one or more folds are empty")
    headers.sort()
    def data_records():
        yield headers
        for key in sorted(source):
            yield [source[key][h] for h in headers]
    return {
        "schema_version": VERSION,
        "columns": {"id": id_col, "group": group_col, "fold": fold_col},
        "folds": folds,
        "rows": len(source),
        "groups": len(groups),
        "fold_rows": sizes,
        "fold_groups": group_sizes,
        "data_sha256": fingerprint(data_records()),
        "manifest_sha256": fingerprint(records),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("seal", "verify"):
        p = sub.add_parser(name, help="create lock" if name == "seal" else "check existing lock")
        p.add_argument("--data", required=True, help="original source CSV")
        p.add_argument("--manifest", required=True, help="ID/group/fold CSV")
        p.add_argument("--folds", type=int, required=True)
        p.add_argument("--id-column", default="id")
        p.add_argument("--group-column", default="group")
        p.add_argument("--fold-column", default="fold")
        p.add_argument("--lock", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        report = audit(args.data, args.manifest, args.folds, args.id_column,
                       args.group_column, args.fold_column)
        if args.command == "seal":
            # Exclusive creation: never replace an existing lock (or either input).
            with args.lock.open("x", encoding="utf-8", newline="\n") as f:
                json.dump(report, f, sort_keys=True, indent=2)
                f.write("\n")
        else:
            try:
                with args.lock.open(encoding="utf-8") as f:
                    old = json.load(f)
            except (OSError, ValueError):
                raise AuditError("lock unavailable or malformed")
            require(type(old) is dict, "invalid lock")
            require(old.keys() == report.keys(), "lock schema differs")
            changed = [k for k in report if json.dumps(old[k], sort_keys=True)
                       != json.dumps(report[k], sort_keys=True)]
            require(not changed, "lock differs: " + ", ".join(changed))
        print(json.dumps(report, sort_keys=True, indent=2))
    except AuditError as exc:
        print("FAIL: " + str(exc), file=sys.stderr)
        return 1
    except (OSError, UnicodeError, csv.Error):
        # Do not echo paths, private row contents or parser diagnostics.
        print("ERROR: unreadable/invalid input or lock already exists", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
