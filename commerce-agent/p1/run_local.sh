#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${LLAMA_SERVER:?set path to llama-server}"
: "${GGUF_MODEL:?set path to official pinned model.gguf}"
PORT="${PORT:-18763}"
OUT="${OUT:-p1/results}"
LOG="$(mktemp)"
"$LLAMA_SERVER" -m "$GGUF_MODEL" --host 127.0.0.1 --port "$PORT" -ngl 0 -t 4 -tb 4 -c 2048 --parallel 1 > "$LOG" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; rm -f "$LOG"' EXIT
for i in $(seq 1 30); do
 if ! kill -0 "$pid" 2>/dev/null; then cat "$LOG"; exit 1; fi
 if curl -fsS --noproxy '*' "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then break; fi
 sleep 1
done
curl -fsS --noproxy '*' "http://127.0.0.1:$PORT/health" >/dev/null
python p1/llm_eval.py --url "http://127.0.0.1:$PORT" --out "$OUT" "$@"
