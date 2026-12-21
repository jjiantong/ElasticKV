#!/usr/bin/env bash
# Single-GPU example. Run both commands from the checkout in the same environment.
set -euo pipefail

model=${MODEL:-meta-llama/Llama-3.1-8B-Instruct}
port=${PORT:-8000}
cli=(python -m vllm.entrypoints.cli.main)

case "${1:-}" in
  serve)
    shift
    export ELASTICKV_BASE_EXPOSURE_STATS=1
    export ELASTICKV_CLOSED_LOOP_DEBUG=${ELASTICKV_CLOSED_LOOP_DEBUG:-0}
    exec "${cli[@]}" serve "$model" \
      --host 127.0.0.1 --port "$port" \
      --dtype half --kv-cache-dtype auto \
      --attention-backend ELASTIC_TRITON_ATTN \
      --max-model-len "${MAX_MODEL_LEN:-32768}" \
      --generation-config vllm --seed 0 \
      --no-enable-prefix-caching --disable-hybrid-kv-cache-manager \
      --kv-cache-memory-bytes "${KV_CACHE_MEMORY_BYTES:-6442450944}" \
      --kv-offloading-backend native --kv-offloading-size "${KV_OFFLOAD_GB:-16}" \
      "$@"
    ;;
  bench)
    shift
    exec "${cli[@]}" bench serve \
      --backend openai-chat --endpoint /v1/chat/completions \
      --base-url "http://127.0.0.1:$port" --model "$model" \
      --dataset-name random --random-range-ratio 0.0 \
      --random-input-len "${INPUT_LEN:-1024}" \
      --random-output-len "${OUTPUT_LEN:-128}" \
      --num-prompts "${NUM_PROMPTS:-16}" \
      --max-concurrency "${MAX_CONCURRENCY:-4}" --ignore-eos \
      "$@"
    ;;
  *)
    echo "Usage: $0 {serve|bench} [additional vllm arguments]" >&2
    exit 2
    ;;
esac
