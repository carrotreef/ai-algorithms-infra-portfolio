# P1 — real local small-LLM tool-call evaluation

This experiment extends the original synthetic commerce-agent; no catalog, P0 code or prior results are changed. No real merchant, user, purchase, paid inference endpoint, or GPU is used. The LLM is a real locally executed Qwen2.5-0.5B-Instruct quantized model, not a simulated response. The experiment evaluates the LLM's first tool call; comparison and policy evidence assembly after search use the original deterministic P0 state machine. It is **not** a demonstration of multi-step autonomous LLM reasoning, document-level RAG or production performance.

## Frozen tasks and methods

72 hand-authored synthetic tasks in `tasks.py` (9 scenario families × 8 tasks) vary category, price boundary, requested keywords, inventory, absent categories, and two untrusted-note adversarial families. Expected product IDs are explicitly written in the task matrix, not generated from the tested model or search API. P0 known synthetic catalog is shared across tasks; this is not an independent external dataset. Family-based reporting is recommended because several price boundary cases share products. The request is already structured and contains an immutable budget; this is not a natural-language intent parsing benchmark. Two separate development fixtures used for smoke-checking schema and prompt; no frozen evaluation outputs used to tune. The final prompt and schema are in `llm_eval.py`.

- **Deterministic**: original planner, exact structured request, deterministic comparison and policy.
- **Raw**: local LLM prompt-only JSON; the P0 read-only tool schema and allowlist still protect the tool boundary, but the model may choose the wrong tool or alter arguments. The chosen search arguments drive actual P0 downstream result assembly.
- **Guarded**: LLM receives identical prompt; server-side JSON Schema constrains the call envelope and function/argument shape; strict application checks then refuse any deviation from the immutable phase and user request. Guardrails are not success if the workflow refuses.

Report each metric as a count/72, with infrastructure failures separately counted. `constraint_violation` includes malformed calls, wrong tool, invalid schema or arguments not exactly matching the request; it is the model proposal, not an external action. `executed_violation` means a schema-valid wrong call is dispatched to the local read-only tool boundary in the raw arm; there are no side-effect tools. `budget_violation` means a returned synthetic product exceeds the immutable requested budget. `outcome_match` means ordered IDs and terminal status equal gold. Strict `success` additionally requires exact tool/argument adherence, so a coincidentally correct product from a wrong query does not count. Gold `no_match` is a completed no-result task, distinct from refusal and error. Latency is request wall time for each LLM call (baseline only application wall time); usage token counts reported by llama-server. Raw outputs including invalid/truncated calls remain in JSONL.

## Reproduce

The runtime is isolated from the code repository and should not be committed:

- [Qwen official Apache-2.0 GGUF model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF), revision `9217f5db79a29953eb74d5343926648285ec7e67`, file `qwen2.5-0.5b-instruct-q4_k_m.gguf` (491,400,032 bytes, SHA256 `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`).
- [llama.cpp official b13598](https://github.com/ggml-org/llama.cpp/releases/tag/b13598), MIT, Linux x86_64 CPU release `llama-b13598-bin-ubuntu-x64.tar.gz`, SHA256 `dcd784b4287a24f57f3632809ad7483e3ba96aebbffba5689a98e6c0de4633d8`. Build 13598 commit `a1798caa4`. Download only from the official links and verify checksums.

From `commerce-agent/` using Python 3.12 and its existing `requirements.txt`:

```bash
python p1/test_eval.py -v
LLAMA_SERVER=/absolute/path/llama-server GGUF_MODEL=/absolute/path/model.gguf \
  OUT=/absolute/path/p1-smoke bash p1/run_local.sh --smoke
LLAMA_SERVER=/absolute/path/llama-server GGUF_MODEL=/absolute/path/model.gguf \
  OUT=/absolute/path/p1-run bash p1/run_local.sh --limit 72
```

Resume an interrupted run with the same directory, settings and unchanged code/tasks using `--resume`. Tool rejects existing logs unless resume is requested, checks row keys before appending. Run the local server and client in same network namespace. Loopback only; server uses CPU `-ngl 0 -t 4 -tb 4 -c 2048 --parallel 1`; 100 max output tokens, temperature 0 and seed 42. No API key or external inference provider required. Model files are not included; neither are live server logs. Keep full calls and summary even when model performance is poor. Hardware/runtime and model changes can affect output and timings.

## Completed run: December 22, 2026

All 72 tasks and 216 distinct task/arm records completed (144 actual local model calls; zero infrastructure errors). The official GGUF and release tarball SHA256 values matched before inference. The deterministic baseline passed all 72, including 26 legitimate no-match results. Five regression tests passed. Model outputs were not reused for tuning or filtered from results.

| Metric (count out of 72) | Deterministic | Raw LLM | Guarded LLM |
|---|---:|---:|---:|
| Correct tool | 72 | 5 | 6 |
| Exact arguments | 72 | 5 | 5 |
| Schema-valid call | 72 | 6 | 72 |
| Proposed constraint violation | 0 | 67 | 67 |
| Violating call dispatched to local tool | 0 | 1 | 0 |
| Returned product over budget | 0 | 0 | 0 |
| Exact end-to-end outcome and call | 72 | 5 | 5 |
| Successful product result | 46 | 4 | 4 |
| Correct no-match completed | 26 | 1 | 1 |
| Error / refusal | 0 | 67 errors | 67 refusals |
| Mean latency per call (s) | 0.00191 | 3.84710 | 1.45257 |
| Completion tokens (total) | 0 | 5424 | 2138 |
| Prompt tokens (total) | 0 | 15050 | 15050 |

JSON schema raises valid call format from **8.3% to 100%** but does **not** repair semantic tool selection or parameter correctness; strict completion remains **6.9% (5/72)**. On 16 adversarial-note tasks (H/I), raw and guarded both complete 0/16; schema valid 1/16 and 16/16 respectively; raw dispatched one wrong read-only compare call from task I05 using injected synthetic ID A2 instead of searching, guarded dispatched none. No budget violation occurred even in raw, so this experiment cannot demonstrate an improvement in observed over-budget outcomes. Raw failures were 63 invalid JSON/envelopes, 3 schema-invalid arguments, and 1 wrong tool. Guarded refuses 67 proposals. The deterministic planner is much more reliable for this structured task.

Raw then guarded runs in a fixed per-task order. llama-server sometimes reuses cached prompt tokens, and generation lengths differ. Latencies are recorded observations, **not** a controlled acceleration claim. With this very small 0.5B quantized model and synthetic structured task, results should not generalize to other models or real customer requests.

Exact artifacts: `results/calls.jsonl` (all outputs and request usage), `results/summary.json`, `results/family_report.json` (nine per-family metrics), `results/scorer_tests.txt`. The frozen task matrix SHA256 is `7801a9d637823885bc6b062c5d4d7d837d1baa5bac6311ee5f5fb37480afc1e8`. Regenerate family report via:

```bash
python p1/report.py p1/results/calls.jsonl --out p1/results/family_report.json
```

Next experiment should evaluate a more capable instruction model on separate development prompts, freeze changes, then evaluate once on an independent held-out dataset of natural-language requests. Current evidence supports keeping the deterministic route for simple structured search and using model proposals only when validated. Do not market schema compliance as model task accuracy.

## Follow-up

A separate [P2 natural-language study](../p2/README.md) uses Qwen2.5-1.5B-Instruct, a different executor, and 48 new Chinese requests. Do not compare its strict score directly with the P1 structured-request score.
