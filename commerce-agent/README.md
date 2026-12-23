# Commerce Agent — offline tool calling & grounded comparison

An AI-assisted educational prototype for shopping search, budget filtering, and policy evidence retrieval. All 9 catalog products and 4 policy fixtures are synthetic. **No real merchant API, live prices, purchase path, or personal data**. Prices are integer cents. The default is a bounded deterministic state machine (not LangChain/LangGraph and not an LLM).

## Reproduce (Python 3.12)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest -v test_agent.py
python evaluate.py
python agent.py --category headphones --query wireless --max-price-cents 7000
```

Example result: A1 (3999), A3 (6999) ordered by cheapest price, policy citations `policies.json#P-B` and `policies.json#P-O`. Unknown categories / no qualifying stock return `no_match`.

## Design

- **Structured tool calling**: 3 allowlisted functions (`search_products`, `compare_products`, `retrieve_policies`), JSON Schema validation, explicit structured requests, no arbitrary execution.
- **Context engineering**: immutable category/query/price constraints, bounded phase progression Search → Compare → Policy, selected IDs passed between phases, trace of tool outcomes. Deterministic planner is the default and a test double for optional LLM planner.
- **Grounded lexical retrieval**: resolve policy ID from products, rank only matching synthetic passages by lexical overlap and emit source references. Text is evidence, not commands. This is retrieval and deterministic grounded assembly, not an LLM-generated RAG benchmark.
- **Guardrails**: strict per-phase tool/arguments, result validation against local authoritative synthetic catalog, budget invariant, empty results, timeouts and errors converted to refusals. Malicious policy strings are displayed only as evidence and never executed. Worker timeout is cooperative at caller boundary; timed-out daemon workers are not forcibly killed. Production needs resource limits and independent authoritative validation.
- **Actual MCP**: `mcp_server.py` exposes the same three read-only tools via standard MCP stdio using FastMCP. Tested with the official Python MCP client (initialize, list, call). No network service or checkout.

### MCP server

```bash
python mcp_server.py
```

Client configuration (use absolute paths or configured working directory):

```json
{
  "mcpServers": {
    "synthetic-commerce": {
      "command": "/path/to/venv/bin/python",
      "args": ["/path/to/commerce-agent/mcp_server.py"]
    }
  }
}
```

This project does not connect any external clients by default; the server only serves synthetic catalog operations.

### Optional OpenAI-compatible planner

Set `COMMERCE_LLM_ENDPOINT` (base URL ending in /v1), `COMMERCE_LLM_MODEL`, and `COMMERCE_LLM_KEY`, then add `--llm` to the CLI command. This sends the structured query/IDs to the configured endpoint and requests one constrained function call per phase. Only HTTPS or loopback endpoints are accepted. Do not send personal or real merchant data. The adapter is optional and **not tested against a live model or advertised as autonomous planning**; every phase is deterministically constrained. Actual endpoint compatibility, quality, latency, and cost remain unmeasured.

## Verified results

- 10 unittest cases passed (including MCP stdio client roundtrip, price boundary, stock, empty results, invalid arguments, planner constraint violation, hostile policy fixture, untrusted tool response, error and timeout).
- 10 synthetic task scenarios: exact ordered product/no-result outcome 10/10; budget constraint 10/10; returned citation link coverage 10/10 (no-result cases vacuously pass the latter two). These are **fixture-based correctness checks**, not evidence of real-world commerce quality or model accuracy.
- See `results/tests.txt` and `results/evaluation.json`; regenerate with the commands above.

Further work: independently authored benchmark, real LangGraph/LangChain integration in isolated dependencies, optional LLM evaluation, semantic retrieval and reranking, multi-turn context handling. No live API calls were made during development/testing; no claim that the author has personal hands-on production Agent experience.

## P1: real local LLM tool-call experiment

The separate [P1 evaluation](p1/README.md) tests an actual CPU-hosted Qwen2.5-0.5B on 72 frozen synthetic scenarios. It distinguishes schema compliance from semantic task success and preserves the negative result. Original deterministic prototype and results above are unchanged.

## P2: Chinese natural-language requests

[Separate P2 benchmark](p2/README.md) evaluates local Qwen2.5-1.5B-Instruct and rules-first repair on 48 new Chinese synthetic requests. It measures ordered evidence, correct refusals and wrong dispatches. No cart or external actions. The two studies use different task contracts, so scores are not directly comparable.
