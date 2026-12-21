#!/usr/bin/env bash
# Run in this checkout's editable vLLM environment, using the same model and
# port for the server and client. Set KV_OFFLOAD_GB for the host memory budget.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
model=${MODEL:-meta-llama/Llama-3.1-8B-Instruct}
port=${PORT:-8000}
cli=("${PYTHON:-python}" -m vllm.entrypoints.cli.main)
export VLLM_BENCHMARK_CUDA_TIMING=0

case "$#:${1:-}" in
  1:full-gpu|1:exact-offload)
    offload=()
    if [[ "$1" == exact-offload ]]; then
      offload=(--kv-offloading-backend native --kv-offloading-size "${KV_OFFLOAD_GB:-16}")
    fi
    exec "${cli[@]}" serve "$model" --host 127.0.0.1 --port "$port" \
      --dtype half --kv-cache-dtype auto --attention-backend TRITON_ATTN \
      --max-model-len "${MAX_MODEL_LEN:-32768}" --generation-config vllm --seed 0 \
      --no-enable-prefix-caching --disable-hybrid-kv-cache-manager \
      --cpu-offload-gb 0 --kv-cache-memory-bytes "${KV_CACHE_MEMORY_BYTES:-6442450944}" \
      "${offload[@]}"
    ;;
  1:bench)
    exec "${cli[@]}" bench serve --model "$model" --base-url "http://127.0.0.1:$port" \
      --backend openai-chat --endpoint /v1/chat/completions \
      --dataset-name random --random-range-ratio 0.0 \
      --random-input-len "${INPUT_LEN:-1024}" --random-output-len "${OUTPUT_LEN:-128}" \
      --num-prompts "${NUM_PROMPTS:-16}" --max-concurrency "${MAX_CONCURRENCY:-4}" \
      --ignore-eos
    ;;
  *)
    echo "Usage: $0 {full-gpu|exact-offload|bench}" >&2
    exit 2
    ;;
esac
