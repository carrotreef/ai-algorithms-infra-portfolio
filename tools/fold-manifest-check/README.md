# Fold Manifest Check

**Freeze your cross-validation protocol before the first model fit.**

A dependency-free, local-only CLI for ML researchers and teams exchanging out-of-fold predictions. A random seed alone cannot tell you whether a new CSV export changed a label, a group slipped across folds, or another experiment used a different assignment. Store one JSON lock alongside your experiment configuration, then verify before training or blending.

- Exact source ID coverage; rejects duplicate or blank IDs and group mismatches.
- Each group belongs to exactly one validation fold; all requested folds must be present.
- Two separate SHA-256 fingerprints: the entire source table, and its ID/group/fold mapping.
- Invariant to CSV row **and column order**, line endings, CSV quoting and an optional UTF-8 BOM; sensitive to exact field values (including whitespace and Unicode).
- Reports only counts and fingerprints, no raw records; no network requests or third-party packages.
- Failed validation or lock drift returns nonzero for CI.

## Try it in 30 seconds

Requires Python 3.9+. No package install needed. From this directory:

```sh
python fold_manifest_check.py verify --data examples/data.csv --manifest examples/manifest.csv --folds 2 --lock examples/lock.json
```

Generate your own lock before fitting models:

```sh
python fold_manifest_check.py seal --data train.csv --manifest folds.csv --folds 5 --lock folds.lock.json
# Before every experiment:
python fold_manifest_check.py verify --data train.csv --manifest folds.csv --folds 5 --lock folds.lock.json
```

If the original group column is `patient_id` and the fold column is `fold_id`, add `--group-column patient_id --fold-column fold_id` to both commands. `--id-column` defaults to `id`. The manifest contains **exactly** the configured three columns, and IDs are read as strings (leading zeroes are preserved). Fold values are canonical integers from 0 to N-1. The source table must have identical IDs and group values; its other columns are also hashed.

Example success (hashes abbreviated here):

```json
{
  "rows": 4,
  "groups": 3,
  "fold_rows": [2, 2],
  "fold_groups": [1, 2],
  "data_sha256": "…",
  "manifest_sha256": "…"
}
```

A group assigned to two folds produces `FAIL: group leakage: same group appears in multiple folds`. A changed label/text with unchanged assignments produces `FAIL: lock differs: data_sha256`. A different valid fold plan produces `FAIL: lock differs: manifest_sha256` (and counts if those change).
Exit 0 = verified/sealed, 1 = audit failed, 2 = invalid CLI/input or inaccessible file. `seal` never overwrites an existing lock. New source or fold plans need a new lock path; review the changes before approving a new experiment.

### CI and reproducibility

Run the exact `verify` command before every training script. Both fingerprints are useful to compare experiment metadata across machines. The SHA is a fingerprint of sorted, canonical JSON records, not the original CSV bytes; do not compare it with `sha256sum train.csv`. This is an integrity check, not an authenticated signature. Keep locks in a trusted location. Hashes are not anonymization: low-entropy datasets can be guessed; aggregate counts also reveal dataset size. Only share locks if dataset rules permit.

**Scope:** Group-aware validation only. Does not generate folds, inspect semantic duplicates, enforce stratification, audit time-series leakage, verify prediction array ordering, or replace review of data provenance. All inputs are loaded in memory and sorted, so this MVP targets small-to-medium CSVs. No GPU is used.

## Tests

```sh
python -m unittest -v
```

Tests exercise the real CLI in subprocesses, including reordered headers/rows, changed source/assignment, group leakage, ID coverage, malformed inputs, Unicode and non-overwriting locks. All examples are synthetic.

## 中文说明

用于机器学习比赛、医学多中心或多视角数据等场景的交叉验证分折门禁。训练前锁定源数据内容与 ID/组/折映射；训练、复现实验及融合前再校验。输入为 UTF-8 CSV，默认列为 id、group、fold，组不能跨验证折，且 ID 必须完全覆盖。无需 pandas 或 GPU。工具只检测显式组泄漏及数据/分折变动，不保证不存在语义近重复、时序或其他泄漏；不要将私人数据或未获准的锁文件提交公开仓库。

MIT License · AI-assisted development
