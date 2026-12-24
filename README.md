# AI Engineering Experiments | AI 工程实验记录

A collection of reproducible experiments in ML systems, vision-language models, and local agents.

## Standalone developer tools

The following tools now have independent repositories, installation instructions, and regression suites:

- [Agent Tool Eval](https://github.com/carrotreef/agent-tool-eval) — tool-call regression evaluation, stability and CI gates.
- [ML Eval Audit](https://github.com/carrotreef/ml-eval-audit) — grouped validation, OOF checks, and prediction contracts.
- [Vision Anomaly Eval](https://github.com/carrotreef/vision-anomaly-eval) — image and pixel metrics, calibration and AUPRO.

The original experiments below remain available for reproducibility and historical references. AI-assisted development, exact test settings, measured results and third-party notices are documented in the project directories.

[Project index](#project-index--项目索引) · [Quick checks](#offline-checks) · [Research roadmap](ROADMAP.md) · [License](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)

## Project index / 项目索引

**Status:** Measured = an actual experiment and saved evidence; Demo = a bounded runnable demonstration; In progress = functionality verified, substantive experiment still pending. Each linked project has its own setup, methods and limitations.

### 01 · AI systems & infrastructure

| Project | Status | Evidence |
|---|---|---|
| <a name="actual-gpu-attention-benchmark"></a>[GPU attention benchmark](gpu-attention/README.md) | Measured · RTX 5060 | PyTorch SDPA vs explicit attention, 12 configurations and 1,440 timings. At B=2, L=1024: 3.88× FP16 and 6.43× BF16 median speedup; smaller FP32 cases can lose. |
| [C++17 collective communication](collective-comm/README.md) | Measured · CPU | Socket-based Ring AllReduce, 25 correctness cases; <a name="cpu-process-tree-allreduce-and-sgd-bucket-benchmark"></a>[multiprocess tree SGD](collective-comm/process-tree/README.md) includes 8,100 timed samples. Not NCCL/HCCL or network scaling. |

### 02 · Vision-language & anomaly detection

| Project | Status | Evidence |
|---|---|---|
| <a name="gpu-vision-language-adaptation"></a>[TinyCLIP adapter](tinyclip-adapter/README.md) | Measured · RTX 5060 | Real adapter training; seen accuracy 15.63% → 75.78%, unseen accuracy 25% → 1.17%. [Transfer calibration](tinyclip-adapter/transfer/README.md) recovers unseen accuracy with a seen-class cost. |
| <a name="real-industrial-anomaly-benchmark-noncommercial-research"></a>[Industrial anomaly detection](industrial-ad/README.md) | Measured · CPU | Two MVTec AD categories, 161 official test images; DINO token matching image AUROC .993/.992. Noncommercial evaluation only. |
| <a name="frozen-clip-anomaly-scoring-advanced-experiment"></a>[Frozen CLIP anomaly scoring](clip-anomaly/README.md) | Measured · CPU | Synthetic defects, five held-out categories; fusion AUROC .5975 vs raw pixels .7105. Negative result retained. |
| <a name="pretrained-vision-language-alignment"></a>[Vision-language alignment](vlm-alignment/README.md) | Measured · CPU | Quantized CLIP ONNX zero-shot prompts; Fashion-MNIST 200-image subset 52.5% → 56.5% top-1. Retrieval AP did not improve. |
| [Toy visual anomaly detection](#toy-visual-anomaly-detection) | Demo · CPU | Source-disjoint digit samples with synthetic defects. Global kNN AUROC .8824; not industrial validation. |

### 03 · LLM agents, retrieval & fine-tuning

| Project | Status | Evidence |
|---|---|---|
| <a name="commerce-agent--tool-calling-and-grounded-comparison"></a>[Commerce Agent](commerce-agent/README.md) | Measured · CPU | Local MCP stdio and deterministic planner; <a name="real-local-llm-commerce-tool-call-evaluation"></a>[P1](commerce-agent/p1/README.md) 72-task Qwen tool-call study and <a name="chinese-natural-language-shopping-agent-local-qwen-evaluation"></a>[P2](commerce-agent/p2/README.md) 48 fresh Chinese prompts with failure traces. |
| <a name="in-progress-tool-call-lora-training"></a>[Tool SFT / LoRA](tool-sft/README.md) | In progress | 2,880 train / 288 dev / 432 test synthetic tasks, frozen digests and tiny random-model CPU smoke verified. Pretrained-model training and test evaluation pending. |
| [Offline retrieval evaluation](#offline-retrieval-and-evaluation) | Demo · CPU | Word/character TF-IDF, RRF, Recall/MRR/nDCG on 16 synthetic documents and 18 labeled queries. |

<a name="developer-tool--开发工具"></a>

### 04 · Developer tool / 开发工具

[Experiment Audit CLI · Agent Skill · MCP](tools/experiment-audit/README.md) — check grouped K-fold manifests, OOF coverage, probability values and class order. Standalone Python CLI, 11 CLI tests and an optional local MCP stdio integration. No external data or GPU needed. [中文快速上手](tools/experiment-audit/QUICKSTART.zh-CN.md).

- [Trace Audit](tools/trace-audit/README.md) — local JSONL tool-call integrity checker; 18 regression tests, privacy-safe reports, CI exit codes.
- [Fold Manifest Check](tools/fold-manifest-check/README.md) — seal and verify group-aware fold assignments and canonical source fingerprints; 19 regression tests, no pandas or GPU.

## Start here

- **Browse results:** open any project above for raw evidence, exact metrics, negative results and scope.
- **Run a quick local check:** from the repository root, `python3 scripts/check_portfolio.py` (missing dependencies show SKIP). Full setup below.
- **Explore experiments in progress:** [ROADMAP.md](ROADMAP.md) tracks completed pilots and distinguishes next experiments from measured results.

The repository is organized by independent project directories so each experiment can retain its own dependencies, tests and result schema. The two small original Python demos remain at the root to keep their commands and existing links stable.

**中文说明：** 这是 AI 协作搭建的个人学习与实验工程，覆盖 AI Infra、多模态、Agent 与开发工具；保留可复现记录和失败实验，未完成的模型训练不会标作已验证。

## Offline checks

These checks cover the original CPU project suites, not the later GPU, Tool SFT or Experiment Audit experiments. For those, use the individual project instructions and recorded test evidence above.

From the repository root on Linux with Python 3.12 and g++ (C++17), use the current environment for a partial check or set up a dedicated environment for all suites. Only the optional setup step below needs package access.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt -r vlm-alignment/requirements.txt -r commerce-agent/requirements.txt scipy==1.17.0
python scripts/check_portfolio.py --strict
python -B scripts/test_check_portfolio.py -v
```

The checker installs nothing. It uses separate processes so identically named test modules cannot shadow one another. Each command has a 45-second timeout. Compiled files and regenerated reports go into a temporary directory. No model server, downloads, API keys or benchmark sweeps are needed.

| Check | What runs | Required environment |
|---|---|---|
| Navigation and Chinese Agent P2 | README local file links, planner tests and dev/test trace replay | Python standard library |
| Retrieval and toy anomaly | Ranking, source splits, corruption and detector tests | Root requirements |
| VLM and CLIP anomaly | Preprocessing, metrics, splits, masks, kNN and fusion | Root requirements + Pillow |
| Industrial AD | Spatial matching, duplicate detection, thresholds and splits | Vision requirements + SciPy (ONNX Runtime imported at module load) |
| Commerce and P1 | Local MCP stdio, policies, scorer tests and report comparison | Commerce requirements |
| Collectives | Compile and self-test Ring, recalculate tree summary from saved samples | g++ for Ring, Python for tree |

A failure exits 1. Missing or mismatched direct dependencies produce SKIP and also exit 1 with `--strict`. The optional Fashion-MNIST source test reports its own skip when the data is absent, even in strict mode. Tokenizers is pinned for full model inference and unused by these tests. The runner checks file links only, excluding anchors and external URLs.

**Verification on base ec40fbc** — Linux CPU, Python 3.12, existing pinned environment. 39 project tests passed, one Fashion-MNIST test skipped, 25 Ring oracle cases passed. P1 family report, P2 replay and tree CSV matched. Four checker regression tests passed separately. Without ONNX Runtime the industrial suite was skipped and strict mode returned 1. No model weights or external datasets were present in the checkout. These checks cover local logic and saved records. See each project README for full experiments.

## C++17 collective communication

[Build, correctness tests and benchmark methodology](collective-comm/README.md).

```bash
cd collective-comm
g++ -std=c++17 -O2 -pthread -Wall -Wextra -Wpedantic ring_allreduce.cpp -o ring_allreduce
./ring_allreduce --self-test
./ring_allreduce --ranks 4 --elements 65537 --iterations 30 --warmup 5
```

25 oracle cases including one/two/four ranks, unequal and empty chunks. Local UNIX stream socket performance only; not GPU, HCCL/NCCL, InfiniBand, RDMA or multi-node measurements.

## Python quick start (root demos only)

Start again at the repository root. The output commands below regenerate tracked results. Use a scratch checkout to preserve the originals.

Python 3.12. Tested with NumPy 2.3.5 and scikit-learn 1.8.0.

```bash
python -m venv .venv
# Activate the environment for your operating system.
python -m pip install -r requirements.txt
python -m unittest -v
python retrieval.py --output results/retrieval.json
python retrieval.py --query "How do I avoid group leakage in validation?"
python anomaly.py --seed 42 --output results/anomaly.json
```

## Offline retrieval and evaluation

An original, deliberately tiny synthetic corpus (16 snippets and 18 labeled queries) tests lexical retrieval and reciprocal rank fusion of word and character TF-IDF cosine rankings. It returns source passages and IDs, not model-generated answers. The benchmark reports Recall@5, MRR@5 and nDCG@5; no parameters are selected based on these scores.

| Method | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|
| Word n-grams | 0.8889 | 0.8056 | 0.8274 |
| Character n-grams | 1.0000 | 1.0000 | 1.0000 |
| Rank fusion | 0.9722 | 0.9213 | 0.9313 |

The [saved retrieval report](results/retrieval.json) records the run. The fusion did not outperform the character baseline. The corpus was authored to demonstrate behavior and is too small/easy to support generalization claims. This is a retrieval component, not an end-to-end RAG/LLM system. Extend with an independently labeled corpus, larger hard-negative sets, separate tuning/test queries, and latency measurements before claiming practical value.

## Toy visual anomaly detection

Uses the digit images bundled in [scikit-learn load_digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html); source data are not copied into this repository. Split by original image before generating any defects (1,078 train, 359 calibration, 360 test). Fit only unmodified training glyphs. Compare three-nearest-neighbor global pixel distance with max pooled local 3×3 patch distance. Thresholds are 95th percentiles of clean calibration scores; test defects are randomly located 2×2 zero/white/invert edits. We exclude 23 no-op edits, retaining 337 simulated positives, and report the original source counts.

| Method | AUROC | AP | F1 (calibrated threshold) | Clean test FPR |
|---|---:|---:|---:|---:|
| Global kNN | 0.8824 | 0.8957 | 0.7522 | 0.0639 |
| Local patch kNN | 0.7881 | 0.7957 | 0.5635 | 0.0694 |

Local patch scores have lower AUROC than the global baseline, so this experiment does not support claiming patch superiority. These are synthetic edit results on 8×8 digit images, not real manufacturing defects, not independent physical-object splits, not a state-of-the-art system. Real industrial generalization would require appropriately licensed data and held-out objects/categories plus pixel-level labels if evaluating localization.

The [JSON files in results](results/anomaly.json) record the actual run (seed 42). Values may vary slightly with numerical libraries. The MIT license covers only original AI-assisted code and examples that the respective contributors have authority to license. It does not relicense externally supplied code, datasets, model weights, benchmark-derived assets, or dependencies. See [third-party notices](THIRD_PARTY_NOTICES.md); the industrial dataset has noncommercial restrictions and its historical DINO ONNX conversion is not automatically fetched.
