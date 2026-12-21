#!/usr/bin/env bash
# Use this checkout's installed vLLM with its compatible CUDA extensions.
# Use the same MODEL, PORT and Python environment for serve and bench.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
model=${MODEL:-meta-llama/Llama-3.1-8B-Instruct}
port=${PORT:-8000}
served_model=static-fp8-triton
cli=("${STATIC_FP8_PYTHON:-${PYTHON:-python}}" -m vllm.entrypoints.cli.main)
export VLLM_BENCHMARK_CUDA_TIMING=0

case "$#:${1:-}" in
  1:serve)
    chat_template=()
    if [[ -n "${CHAT_TEMPLATE_KWARGS:-}" ]]; then
      chat_template=(--default-chat-template-kwargs "$CHAT_TEMPLATE_KWARGS")
    fi
    exec "${cli[@]}" serve "$model" --served-model-name "$served_model" \
      --host 127.0.0.1 --port "$port" \
      --dtype half --kv-cache-dtype fp8 --attention-backend STATIC_FP8_TRITON \
      --block-size 16 --max-model-len "${MAX_MODEL_LEN:-32768}" \
      --generation-config vllm --seed 0 --enable-chunked-prefill \
      --no-enable-prefix-caching --disable-hybrid-kv-cache-manager \
      --cpu-offload-gb 0 --kv-cache-memory-bytes "${KV_CACHE_MEMORY_BYTES:-6442450944}" \
      "${chat_template[@]}"
    ;;
  1:bench)
    exec "${cli[@]}" bench serve --model "$model" --served-model-name "$served_model" \
      --base-url "http://127.0.0.1:$port" --backend openai-chat \
      --endpoint /v1/chat/completions --dataset-name random --random-range-ratio 0.0 \
      --random-input-len "${INPUT_LEN:-1024}" --random-output-len "${OUTPUT_LEN:-128}" \
      --num-prompts "${NUM_PROMPTS:-16}" --max-concurrency "${MAX_CONCURRENCY:-4}" \
      --ignore-eos --percentile-metrics ttft,tpot --metric-percentiles 90
    ;;
  *)
    echo "Usage: $0 {serve|bench}" >&2
    exit 2
    ;;
esac
