#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)
MODEL="NousResearch/Hermes-3-Llama-3.1-8B"
BACKEND="${1:-ELASTIC_FLASH_ATTN}"

cd "$REPO_ROOT"

if [[ $# -gt 1 ]]; then
  cat >&2 <<EOF
Usage:
  ./scripts/start_quick_start_server.sh [BACKEND]

BACKEND defaults to ELASTIC_FLASH_ATTN.
Examples:
  ./scripts/start_quick_start_server.sh
  ./scripts/start_quick_start_server.sh FLASH_ATTN
EOF
  exit 1
fi

exec vllm serve "$MODEL" \
  --attention-backend "$BACKEND" \
  --kv-offloading-size 64 \
  --disable-hybrid-kv-cache-manager \
  --no-enable-prefix-caching \
  --max-model-len 8192 \
  --kv-cache-memory-bytes 2147483648
