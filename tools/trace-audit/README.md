# Trace Audit

**Catch broken LLM tool-call traces before they poison your evals.**  
A tiny, offline JSONL integrity checker for agent developers and CI. No LLM, API keys, database, telemetry, or runtime dependencies.

An agent replay may look complete while a tool returned twice, an argument string was malformed, or a result was never logged. Trace Audit reports these structural faults without copying private arguments, result values, tool names, call IDs or trace IDs into its report.

## 30-second start

Python 3.10+; run from this directory:

~~~sh
python trace_audit.py examples/clean.jsonl --format text
# PASS | 6 records | 3 ordered pairs | 0 tool errors | 0 issues

python trace_audit.py examples/broken.jsonl --format text
# FAIL | 6 records | 0 ordered pairs | 0 tool errors | 6 issues
# line 1: invalid_arguments
# line 1: missing_result
# line 2: duplicate_call (related line 1)
# line 3: orphan_result
# line 4: result_before_call (related line 5)
# line 6: duplicate_result (related line 4)
~~~

Optional local install (with setuptools >=61 available): `python -m pip install --no-build-isolation .`; use `trace-audit` instead of `python trace_audit.py`. Not published on PyPI.

## Input contract (UTF-8 JSONL)

Each nonblank line is one JSON object. Normalize your framework's export to these two event types; this is not a universal OpenAI, LangChain or MCP log parser.

~~~json
{"type":"call","trace_id":"session-1","call_id":"c1","name":"search","arguments":{"query":"tea"}}
{"type":"result","trace_id":"session-1","call_id":"c1","status":"ok","result":["tea"]}
~~~

| Field | Rule |
|---|---|
| type | `call` or `result` |
| call_id | Nonblank string. Unique per trace; calls and results use the same ID. |
| trace_id | Optional nonblank string; omitted means one shared default trace. |
| name | Required nonblank string on calls. |
| arguments | Required object or JSON string decoding to an object on calls. |
| result | Required on results; any JSON value, including null. |
| status | Optional `ok` (default) or `error` on results. |

Unknown fields are ignored. Multiple concurrent calls may finish in any order, but every ID must have exactly one call before its result. Reused IDs in separate explicitly identified traces are fine. Duplicate JSON object keys, invalid UTF-8 and nonstandard constants such as NaN are rejected.

## CI integration

~~~sh
python trace_audit.py trace.jsonl > audit.json
python trace_audit.py trace.jsonl --fail-on-tool-error
cat trace.jsonl | python trace_audit.py - --max-issues 20
~~~

Exit 0 = structurally clean, 1 = integrity issues (or observed tool error with the policy flag), 2 = usage/I/O error. An empty log fails too. JSON output is the default, contains aggregate counts and bounded issue details with line numbers; line 0 marks a trace containing no records. `--max-issues` caps detail count in discovery order, not totals. Use 0 for only aggregate counts.

A few useful findings:

| Code | Why it matters |
|---|---|
| invalid_arguments | The tool may have received a malformed or non-object argument payload. |
| duplicate_call/result | Duplicate event IDs make replay ambiguous. |
| missing_result | An unfinished or truncated trace could bias eval results. |
| orphan_result | A result cannot be associated with any logged call. |
| result_before_call | Event ordering is inconsistent. |
| missing_result_payload | The terminal event lacks its result field. |

Tool errors (`status: error`) are counted separately; an error response can be a correctly logged event. `ordered_pairs` counts first call/result pairs sharing an ID with correct ordering, even if other validation findings exist.

## Privacy and limits

- Does not execute tools, post data, or contact any model or server. Keep the original trace local.
- Reports only fixed finding codes, counts, and line numbers; no payload-derived strings. Counts/patterns and source line positions can still be sensitive.
- Structural validation, not JSON Schema validation for tool arguments, semantic success, replay execution, or secret scanning. A clean report does **not** prove your agent performed the right action or a trace has all events.
- Complete trace inputs are expected. Deliberately partial or out-of-order exports will be flagged.
- Reads one input line at a time; memory grows with unique IDs, so this is not a constant-memory audit for untrusted multi-GB logs.

Tests: `python -m unittest discover -s tests -v` (includes actual CLI invocations and privacy checks). Original AI-assisted implementation and synthetic examples, MIT licensed.

## 中文简介

**Trace Audit 是一个面向 Agent 工程师的本地调用链完整性检查 CLI。** 不需要模型、GPU、API Key 或第三方运行库。把框架日志规范化为上述 JSONL，检查 tool call 与 result 是否一一对应、ID 是否重复、参数能否解析、结果是否先于调用等；JSON 报告默认不包含工具名、参数、结果及用户 ID，可作为评测前的 CI 门禁。

运行方法：`python trace_audit.py examples/broken.jsonl --format text`，退出码 1 表示发现异常。该工具不是语义评测器，也不能证明 Agent 执行正确。仅报告结构问题，不发送日志，不调用任何工具。

License: [MIT](LICENSE).
