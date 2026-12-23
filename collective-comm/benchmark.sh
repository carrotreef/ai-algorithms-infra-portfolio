#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
BIN="${RING_BIN:-./ring_allreduce}"
"$BIN" --self-test
for args in '--ranks 0' '--elements -1' '--ranks 64 --elements 10000000' '--iterations 0' '--ranks 2 --elements'; do
  if "$BIN" $args; then
    echo "unexpected success: $args" >&2
    exit 1
  fi
done
for ranks in 1 2 4; do
  for n in 1024 65537 262147; do
    "$BIN" --ranks "$ranks" --elements "$n" --iterations 30 --warmup 5
  done
done
