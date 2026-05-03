#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)
MODEL="NousResearch/Hermes-3-Llama-3.1-8B"
TRACE_DIR="$REPO_ROOT/results/debug_traces"

cd "$REPO_ROOT"

if [[ $# -eq 0 ]]; then
  exec vllm serve "$MODEL" \
    --attention-backend FLASH_ATTN \
    --kv-offloading-size 128 \
    --disable-hybrid-kv-cache-manager \
    --no-enable-prefix-caching \
    --kv-cache-memory-bytes 2147483648
fi

if [[ $# -eq 2 && "$1" == "--debug" ]]; then
  TRACE_FILENAME="$2"
  mkdir -p "$TRACE_DIR"
  exec env \
    ELASTIC_KV_DEBUG=1 \
    ELASTIC_KV_DEBUG_JSONL="results/debug_traces/$TRACE_FILENAME" \
    vllm serve "$MODEL" \
      --attention-backend FLASH_ATTN \
      --kv-offloading-size 128 \
      --disable-hybrid-kv-cache-manager \
      --no-enable-prefix-caching \
      --kv-cache-memory-bytes 2147483648
fi

if [[ $# -ge 1 && "$1" == "--debug" ]]; then
  echo "Error: --debug requires a trace filename, e.g. --debug scheduler_steps.jsonl" >&2
  exit 1
fi

echo "Error: unsupported arguments. Usage: $0 [--debug <trace_filename>]" >&2
exit 1
