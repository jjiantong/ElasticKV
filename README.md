# ElasticKV

ElasticKV is a library for LLM inference and serving, which is built upon [vLLM](https://github.com/vllm-project/vllm) (0.15.0).
The current implementation extends vLLM with an ElasticKV-specific scheduler/KV-management path and a Triton attention backend that can execute with a mixture of full-precision and base-precision KV blocks under memory pressure.


## What is implemented

The current runtime adds the following pieces to vLLM:

- **Elastic logical KV state.** KV blocks are tracked independently from their current physical representation. 
- **Base-ready execution.** A request can continue when the required KV is available at the minimum base representation instead of waiting for every KV block to be restored to full precision.
- **Pressure-triggered FULL -> BASE demotion.** The scheduler estimates an upcoming GPU KV-block shortage. Under pressure, adjacent logical blocks can be converted into a compact representation so that one physical GPU block can be released.
- **Exact CPU backing and restore.** Native vLLM KV offloading is used as the CPU backing path so that BASE-resident data can later be restored to full KV when capacity is available.
- **Mixed-layout Triton attention.** `ELASTIC_TRITON_ATTN` consumes the runtime FULL/BASE metadata and executes decoder self-attention over the mixed-fidelity layout.


---

## Installation


### Requirements

For the current branch, we recommend:

- Linux
- Python 3.12
- a GPU/software stack supported by vLLM 0.15.0
- enough host DRAM for the CPU KV-offloading buffer requested with `--kv-offloading-size`
- access to the model weights you plan to serve


### Recommended installation: Python-only overlay

The current `ELASTIC_TRITON_ATTN` path does not require rebuilding vLLM's native C++/CUDA extensions. Reuse the native binaries from a vLLM wheel and install this repository in editable mode.

#### NVIDIA

```bash
conda create -n elastic-env python=3.12 -y
conda activate elastic-env
python -m pip install -U uv pip

git clone https://github.com/jjiantong/ElasticKV.git
cd ElasticKV
mkdir -p _wheels
python -m pip download --no-deps "vllm==0.15.0" -d _wheels

VLLM_USE_PRECOMPILED=1 VLLM_PRECOMPILED_WHEEL_LOCATION="$(ls _wheels/vllm-0.15.0-*.whl | head -n 1)" uv pip install --editable .
```

This uses the compiled libraries from the upstream wheel while keeping the Python/Triton source in this checkout editable.

#### AMD ROCm

> [!WARNING]
> AMD/ROCm is not yet a validated ElasticKV result platform in the checked-in evaluation suite.


Use Python 3.12 and an upstream **vLLM 0.15.0 ROCm wheel matching the installed ROCm version and GPU architecture**. For example, upstream vLLM provides a ROCm 7.0 wheel family for vLLM 0.15.0.

First establish a working ROCm/PyTorch environment and obtain the matching vLLM wheel following the [upstream vLLM ROCm installation guide](https://docs.vllm.ai/en/v0.15.0/getting_started/installation/gpu/). Then point the ElasticKV editable install at that exact wheel:

```bash
conda create -n elastic-env python=3.12 -y
conda activate elastic-env
python -m pip install -U uv pip

git clone https://github.com/jjiantong/ElasticKV.git
cd ElasticKV

# Replace this with the exact vLLM 0.15.0 ROCm wheel downloaded for the machine.
export VLLM_PRECOMPILED_WHEEL_LOCATION=/absolute/path/to/the-vllm-0.15.0-rocm-wheel.whl

VLLM_USE_PRECOMPILED=1 uv pip install --editable .
```


### When is a full source build needed?

A full native build is **not recommended for normal ElasticKV use**. You need it only if you intentionally modify or use native compiled code, such as upstream vLLM C++/CUDA/HIP sources under `csrc/`, or other native extensions for which the precompiled wheel is no longer ABI/source compatible.

A full build can be started with:

```bash
uv pip install --editable .
```

This can take quite some time.

Alternatively, you can use pre-compiled wheels for a faster initial full build, and use [incremental compilation workflow via CMake](https://docs.vllm.ai/en/latest/contributing/incremental_build/) for the subsequent changes on C++/CUDA kernels.
```commandline
mkdir -p _wheels
pip download "vllm==0.15.0" -d _wheels

VLLM_USE_PRECOMPILED=1 VLLM_PRECOMPILED_WHEEL_LOCATION="$(ls _wheels/vllm-0.15.0-*.whl | head -n 1)" uv pip install --editable . --torch-backend=auto
```

<!-- > [!WARNING]
> Prebuilt wheels may include FlashMLA, but source builds disable FlashMLA by default. To enable it, set `VLLM_BUILD_FLASHMLA=1` for pip/uv builds or pass `-DVLLM_BUILD_FLASHMLA=ON` to CMake. -->



## Quick Start (First Example)


### 1. Start an ElasticKV server

```bash
conda activate elastic-env
cd /path/to/ElasticKV

export KV_OFFLOAD_GB=16

python -m vllm.entrypoints.cli.main serve meta-llama/Llama-3.1-8B-Instruct \
  --dtype half \
  --kv-cache-dtype auto \
  --attention-backend ELASTIC_TRITON_ATTN \
  --max-model-len 32768 \
  --generation-config vllm \
  --no-enable-prefix-caching \
  --disable-hybrid-kv-cache-manager \
  --seed 0 \
  --cpu-offload-gb 0 \
  --kv-offloading-size 256 \
  --kv-offloading-backend native \
  --port 8000
```

We enable KV cache offloading using the default `native` backend `--kv-offloading-size` is in GiB and allocates the CPU KV-offloading budget. Choose a value appropriate for the host DRAM available on the machine. 

### 2. Run a small synthetic serving benchmark

Open a second terminal on the same machine and run the serving benchmark. We use a random workload to avoid external benchmark datasets for the first example. 

```bash
conda activate elastic-env
cd /path/to/ElasticKV

python -m vllm.entrypoints.cli.main bench serve \
  --backend openai-chat \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --endpoint /v1/chat/completions \
  --base-url "http://127.0.0.1:8000" \
  --dataset-name random \
  --random-input-len 1024 \
  --random-output-len 128 \
  --random-range-ratio 0.0 \
  --num-prompts 16 \
  --max-concurrency 4 \
  --ignore-eos
```
A successful low-pressure  run proves that the model, vLLM runtime, Elastic attention backend, and API path can start. It does **not necessarily trigger FULL -> BASE demotion**.


---

## Exercising the ElasticKV path

ElasticKV becomes interesting when GPU KV capacity is under pressure. The formal evaluation suite creates controlled pressure with fixed KV-cache budgets, larger inputs, and higher concurrency.

A representative **A100-style research configuration** is:

```bash
python -m vllm.entrypoints.cli.main serve meta-llama/Llama-3.1-8B-Instruct \
  --dtype half \
  --kv-cache-dtype auto \
  --attention-backend ELASTIC_TRITON_ATTN \
  --max-model-len 32768 \
  --generation-config vllm \
  --no-enable-prefix-caching \
  --disable-hybrid-kv-cache-manager \
  --seed 0 \
  --cpu-offload-gb 0 \
  --kv-cache-memory-bytes 21474836480 \
  --kv-offloading-size 256 \
  --kv-offloading-backend native \
  --port 8000
```

and a corresponding pressure workload is:

```bash
python -m vllm.entrypoints.cli.main bench serve \
  --backend openai-chat \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --endpoint /v1/chat/completions \
  --base-url http://127.0.0.1:8000 \
  --dataset-name random \
  --random-input-len 4096 \
  --random-output-len 1024 \
  --random-range-ratio 0.0 \
  --num-prompts 600 \
  --max-concurrency 36 \
  --ignore-eos
```

These values are included only as a known research configuration. Do not copy the 20 GiB KV budget, 256 GiB CPU backing budget, or concurrency 40 blindly to another GPU.



---

## Repository layout

The most relevant ElasticKV implementation files are:

```text
vllm/v1/core/elastic_block_state.py
    Logical block/pair representation and request readiness state.

vllm/v1/core/kv_cache_manager.py
    Elastic logical/physical KV bookkeeping, demotion candidates,
    state transitions, and restore-related management.

vllm/v1/core/sched/scheduler.py
    Scheduling integration, running-block shortage estimation,
    pressure-triggered demotion, readiness handling, and restore scheduling.

vllm/v1/attention/elastic_metadata.py
    Mixed FULL/BASE attention metadata and layout classification.

vllm/v1/attention/backends/elastic_triton_attn.py
vllm/v1/attention/ops/elastic_triton_unified_attention.py
    The recommended ElasticKV mixed-fidelity attention path.

vllm/v1/worker/elastic_transition_engine.py
    GPU transition execution for FULL/BASE materialization and restore.

vllm/v1/kv_offload/elastic_cpu_backing.py
vllm/v1/kv_offload/elastic_restore.py
    CPU exact backing and restore support.

scripts/evaluation/
    Paper-oriented experiment runners. Reproducibility-focused, but many are
    intentionally pinned to the original cluster environment.

scripts/quality/
    LongBench/LongBench-v2 quality evaluation workflows.

scripts/regression/
    GPU regression and profiling anchors.

data/workloads/
    Small checked-in workload traces used by selected experiments/smoke tests.
```
