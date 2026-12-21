#!/usr/bin/env bash
# All-BASE accuracy control. TRITON_ATTN writes 16-bit K/V with zero low bytes.
# Use this checkout's editable vLLM installation in a separate environment.
set -euo pipefail
if (( $# != 0 )); then
  echo "Usage: MODEL=/path/to/model bash $0" >&2
  exit 2
fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
model=${MODEL:-meta-llama/Llama-3.1-8B-Instruct}
exec "${PYTHON:-python}" -m vllm.entrypoints.cli.main serve "$model" \
  --host 127.0.0.1 --port "${PORT:-8000}" \
  --dtype half --kv-cache-dtype auto --attention-backend TRITON_ATTN \
  --max-model-len "${MAX_MODEL_LEN:-32768}" --generation-config vllm --seed 0 \
  --no-enable-prefix-caching --disable-hybrid-kv-cache-manager \
  --kv-cache-memory-bytes "${KV_CACHE_MEMORY_BYTES:-6442450944}"
