# 实验路线图 / Portfolio research roadmap

**Current status:** P0–P2 measured CPU pilots and follow-ups, P4 measured single-GPU pilot; P3 has verified CPU functionality but pretrained-model training is pending. 本页区分后续设计与已完成的实测原型；任何结果必须来自真实运行、测试与记录。

| Track | State | Next evidence needed |
|---|---|---|
| P0 · [Vision-language anomaly detection](industrial-ad/README.md) | Measured | More licensed categories, held-out objects and localization evaluation |
| P1 · [Commerce Agent](commerce-agent/README.md) | Measured | Fresh multi-step tasks; wrong-dispatch and refusal safeguards |
| P2 · [Collective communication](collective-comm/README.md) | Measured CPU & single-GPU pilots | Gloo, then authorized distributed GPU validation and overlap tests |
| P3 · [Tool SFT / LoRA](tool-sft/README.md) | Training pending | Pretrained-model baseline, GPU fit, frozen test comparison |
| P4 · [TinyCLIP adapter](tinyclip-adapter/README.md) | Measured | Improve held-out transfer without severe loss on seen classes |

The [Experiment Audit](tools/experiment-audit/README.md) tool supports grouped validation and OOF verification across tracks.

## P0 — Vision-language defect retrieval and zero-shot anomaly detection

**Question:** Can a lightweight vision-language method recognize unseen defect categories while preserving localization quality?

**Pilot complete:** [Frozen CLIP few-shot anomaly scoring](clip-anomaly/README.md), synthetic defects on public Fashion-MNIST: 100 held-out source pairs across five categories; CLIP calibrated fusion image macro AUROC .5975 vs raw pixels .7105. [Follow-up industrial benchmark](industrial-ad/README.md) evaluates CLIP and DINOv2 on two official MVTec AD categories (161 test images), with noncommercial research-only dataset usage. Learned adapters and broader multi-category validation remain proposed.

- Baseline: frozen CLIP image and text encoders, normal/anomalous text prompts, cosine score; compare a frozen visual-only nearest-neighbor baseline.
- Data: begin with public, license-verified image data and synthetic defects; industrial benchmark only after verifying its redistribution and use terms. Split by physical object before augmentation; use held-out categories for the zero-shot test; keep tuning and test sets separate.
- Experiments: bare prompts vs prompt ensembling; global vs patch features; visual-only vs image-text scoring; optional adapter learned on permitted training categories only.
- Metrics: image AUROC/AP, pixel AP/AUROC (when masks exist), calibration-set threshold and test false-positive rate, per-class scores, latency and peak VRAM. Report negative ablations as well.
- Deliverables: reproducible config, split manifest, feature-cache hash, evaluation script, result CSV, visualization, short model/data card. Start with 32 examples on CPU or one GPU; scale only after consistency is checked.
- Interview topic: explain why image-level accuracy alone cannot establish unseen-category localization performance.

## P1 — LLM commerce Agent with measurable end-to-end reliability

**Question:** Does constrained tool calling improve task success relative to a free-form planner?

**Pilot complete:** [P1 real Qwen tool-call evaluation](commerce-agent/p1/README.md), 72 synthetic tasks. JSON Schema compliance rose from 6/72 to 72/72, but both model methods completed only 5/72, versus 72/72 for the deterministic planner. [Follow-up Chinese request evaluation](commerce-agent/p2/README.md) uses a larger local Qwen and 48 new tasks; rules 42/48 strict, rules-first hybrid 44/48 strict but more wrong dispatches. This separate benchmark cannot establish a longitudinal improvement over the original. Multi-step reasoning remains untested.

- Extend the existing [offline commerce agent](commerce-agent/README.md) with a small openly licensed instruction model, using a local inference adapter, a strict tool schema, and the existing MCP service. Keep all product and policy data synthetic; no real transactions.
- Construct 100–200 labeled tasks (ordinary, ambiguous, empty stock, budget conflict, invalid tool, timeout, hostile retrieved text). Split by scenario family, not paraphrase.
- Baselines: deterministic state machine, unconstrained planner, schema-constrained planner; ablate retry budget, structured retrieval, and context compression.
- Metrics: exact tool selection and argument accuracy, end-to-end task success, constraint violations, unsupported claims, p50/p95 latency, token counts. Preserve failure logs; do not use an LLM judge as the only metric.
- Deliverables: local inference configuration, tool trace format, unit/integration tests, frozen test fixtures, evaluation report. Optional small LoRA experiment only if baseline failure analysis supports it.
- Interview topic: MCP vs application orchestration, idempotency, timeouts, context engineering, and independent verification of tool results.

## P2 — Collective communication and small-model training efficiency

**Question:** When does communication dominate distributed training, and what does batching change?

**CPU pilot complete:** [Multiprocess tree SGD benchmark](collective-comm/process-tree/README.md), 2–4 ranks, 81 statistics groups and 8,100 measured samples. Sequential buckets increased communication time; full-step timing remained noisy. Gloo, NCCL and asynchronous GPU overlap remain proposed. [Single-GPU attention pilot](gpu-attention/README.md) separately measures PyTorch SDPA on an RTX 5060; 1,440 timings and numerical checks, not distributed NCCL training.

- Extend [CPU Ring AllReduce](collective-comm/README.md) with a PyTorch distributed microbenchmark (CPU/Gloo first; NCCL only on authorized idle CUDA resources).
- Verify all-reduce equivalence across ranks and data types before timing. Compare synchronous vs asynchronous calls, message sizes and, if isolated resources permit, single vs dual GPU training of a tiny public-data model.
- Measure warm-up-controlled p50/p95 communication latency, effective payload bandwidth, peak device memory and samples/s. Synchronize correctly, repeat runs, record software/device topology at a non-sensitive level. Do not conflate algorithm bandwidth and hardware link bandwidth or claim RDMA/HCCL experiments without that hardware.
- Add a small C++ benchmark utility and explain why reduce-scatter/all-gather decomposition, bucket size and overlap matter; optional CUDA profiling only in approved environments.
- Deliverables: test oracle, benchmark runner, hardware-neutral result schema, plots, failure reproduction guide, results and limitations. CPU-only smoke tests must work independently.
- Interview topic: ring vs tree, latency/bandwidth tradeoff, collectives ordering, deadlock and numerical differences.

## P3 — Tool-call SFT / LoRA (training pending)

[Tool SFT](tool-sft/README.md): independent scenario-template and entity-family splits, 2,880 train / 288 dev / 432 test examples, frozen hashes, validated CPU tiny-model training and adapter reloading. Formal pretrained-model baseline and GPU LoRA training are pending resource availability; the tiny random model results are functionality only. Avoid claiming superiority to deterministic rules without paired independent evaluation.

## P4 — GPU vision-language adapter (pilot completed)

[TinyCLIP Fashion-MNIST adapter](tinyclip-adapter/README.md): actual RTX 5060 fit, 96 train images on six seen classes and 640 test images over ten classes. Severe unseen-category collapse despite seen-category gains. [Transfer follow-up](tinyclip-adapter/transfer/README.md) used fresh frozen test images and held-out development classes; harmonic mean 24.06% versus original 2.31% and frozen 18.29%, with large seen-class accuracy cost. Further improvement not established.

## Definition of done

For each project: (1) verified license/provenance; (2) deterministic smoke test; (3) reproducible versioned comparison; (4) raw measurements and limitations; (5) short personal walkthrough and ability to explain/modify a core component. Commit source, synthetic fixtures, configuration and appropriately shareable aggregate results only; never publish credentials, restricted datasets, model weights without permission, or confidential research.

## Primary references

- [PyTorch distributed documentation](https://docs.pytorch.org/docs/stable/distributed.html)
- [Hugging Face PEFT LoRA documentation](https://huggingface.co/docs/peft/package_reference/lora)
- [Model Context Protocol tools specification](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)
