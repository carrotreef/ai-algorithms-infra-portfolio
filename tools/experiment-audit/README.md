# Experiment Audit

Catch a patient, device or source image appearing in multiple validation folds before computing a score. Check whether each sample has exactly one out-of-fold (OOF) probability vector from its assigned fold. AI-assisted, MIT. [中文快速上手](QUICKSTART.zh-CN.md)

## Run locally

Copy or unzip the entire `experiment-audit` directory. Use Python 3.10+ from this directory. The standalone CLI also works if you copy only [scripts/audit.py](scripts/audit.py). It uses the standard library and reads local CSV files without writing to them. For a compatible Agent Skills host, copy the directory under its skills search path, preserving the name and [SKILL.md](SKILL.md). Discovery depends on your host.

```sh
python3 -I scripts/audit.py examples/folds.csv --folds 2 --oof examples/oof.csv --classes cat dog
python3 -I test_cli.py -v
python3 -I scripts/audit.py examples/leak.csv --folds 2
```

The first command checks four synthetic samples across three groups, with deliberately shuffled predictions. The last command intentionally exits 1. Lines 2 and 3 share group g1 but disagree on the validation fold. Review the group assignment upstream before retraining.

## Input contract

Use UTF-8 CSV (optional BOM), one header, no empty fields, control characters or surrounding whitespace. IDs are exact case-sensitive strings, so 001 and 1 differ. Keep the positional manifest first. Supply K independently of the CSV. Use 2 through 1,000,000 folds numbered 0 through K−1 without padding.

| File | Exact header example | Rules |
|---|---|---|
| [Manifest](examples/folds.csv) | `sample_id,group_id,fold` | One row per sample, one validation fold per group, all folds populated |
| [Optional OOF](examples/oof.csv) | `sample_id,fold,p_cat,p_dog` | One matching row per manifest ID, in any row order. No extra IDs |

Supply both `--oof` and `--classes` or neither. Use two or more distinct ordered labels from the model contract. Prefix each probability column with `p_`. Each value must parse as a finite Python float in [0,1]. Absolute row-sum error must be at most 1e-6. For binary models export both probabilities. This contract excludes multilabel scores, logits and repeated splits.

## Use in a pipeline

| Exit | Output | Action |
|---|---|---|
| 0 | JSON on stdout, pass | Proceed with the checked scope |
| 1 | JSON on stdout, fail | Block scoring and inspect findings |
| 2 | Diagnostic on stderr | Check arguments, files, encoding or schema including class order |

Gate scoring on exit 0. Preserve stderr separately. Sample, group and OOF totals count unique keys. A null OOF total means manifest-only mode. Fold counts include duplicate rows with valid fold numbers. Missing folds count absent indices. Other issues count offending rows, comparing repeats to the first assignment. One row can trigger several issues. Up to three physical line numbers per issue are included. Use the manifest for `manifest_*` and `missing_from_oof`, the prediction file for `oof_*`. Reports omit raw IDs.

**Limits.** Memory scales with unique samples and groups. Coverage is relative to the manifest. Rows absent from both inputs require an independent inventory. The check cannot verify which data trained a model, infer group identity, detect mislabeled values behind correct headers, or rule out time and feature leakage. Run once per repeat. No models, network access or GPU required.

## Optional local MCP tool (Linux)

The CLI remains dependency-free. In an environment with `mcp==1.29.0` and
`jsonschema==4.26.0`, configure your client to launch the first command
from this folder. The second runs the integration test.

```sh
python3 -B scripts/mcp_stdio.py --root examples
python3 -I test_mcp.py -v
```

Call `audit_folds` with `{"manifest":"folds.csv","folds":2,"oof":"oof.csv","classes":["cat","dog"]}`.
Omit both optional fields for manifest-only checks. Read `structuredContent.status`:
`pass` means the requested checks passed, `fail` reports findings, and
`error` means the audit was incomplete. Stop on transport errors too.

Use a dedicated trusted local directory containing only approved CSV files.
The client cannot change the root. Paths must be explicit relative names
ending in `.csv`. Traversal, symlinks, multiple hard links and special files
are rejected. Stdio only, no listener or network calls. Reports omit paths
and sample IDs. Aggregate counts and line numbers remain visible to the client.
