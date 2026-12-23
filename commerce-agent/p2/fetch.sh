#!/usr/bin/env bash
set -eu
mkdir -p .local
if [ ! -f .local/model.gguf ]; then
  curl -fsSL --retry 2 --max-filesize 1117320736 https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/91cad51170dc346986eccefdc2dd33a9da36ead9/qwen2.5-1.5b-instruct-q4_k_m.gguf -o .local/model.gguf
fi
echo '6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e  .local/model.gguf' | sha256sum -c -
