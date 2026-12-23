#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
: "${LLAMA_SERVER:?set LLAMA_SERVER}"
bash fetch.sh
"$LLAMA_SERVER" -m .local/model.gguf --host 127.0.0.1 --port 18769 -ngl 0 -t 4 -tb 4 -c 2048 --parallel 1 >.local/server.log 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
for i in {1..60}; do
    kill -0 "$pid"
    if curl -fsS --noproxy '*' http://127.0.0.1:18769/health >/dev/null 2>&1; then break; fi
    sleep 1
done
kill -0 "$pid"
python evaluate.py "$@"
