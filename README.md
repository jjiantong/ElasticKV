# ElasticKV

Official implementation of our paper (**ICLR 2027**):

> **[Does Execution Require Target KV Fidelity? A Mixed-Fidelity KV Runtime for LLM Serving](https://arxiv.org/abs/2609.33536)**  
> *[Jiantong Jiang](https://jjiantong.github.io/)<sup>1</sup>, [Yue Yang](https://www.linkedin.com/in/yue-yang-982714286/)<sup>2</sup> [Peiyu Yang](https://ypeiyu.github.io/)<sup>1</sup>, [Feng Liu](https://fengliu90.github.io/)<sup>1</sup>  
> <sup>1</sup>The University of Melbourne, <sup>2</sup>Maincode

![](docs/iclr27_elastickv.jpg)

ElasticKV is a mixed-fidelity KV runtime for LLM serving. The key idea is that **target KV fidelity need not gate execution**. Under GPU memory pressure, ElasticKV allows requests to continue executing with compact *BASE* KV states and asynchronously restores them to *TARGET* fidelity when resources become available.


[**Overview**](#overview) 
| [**Installation**](#installation) 
| [**Quick Start (First Example)**](#quick-start) 
| [**Running Under KV Cache Pressure**](#running-under-kv-cache-pressure) 
| [**Evaluation**](#evaluation)
| [**Supported Configurations**](#supported-configurations)
| [**Citation**](#citation)

---


## Overview

ElasticKV realizes mixed-fidelity execution through three coordinated mechanisms:

- **Pair-structured KV layout.** Packs compact BASE states into fewer physical blocks, turning fidelity reduction into reusable GPU KV capacity.

- **Dual-mode elastic attention.** Directly executes mixed-fidelity KV while preserving the native TARGET-only attention path.

- **Pressure-aware fidelity management.** Dynamically demotes KV blocks under memory pressure and asynchronously restores TARGET fidelity when sufficient resources become available.


## Installation

### Requirements

- Linux
- Python 3.12
- NVIDIA GPU with a compatible CUDA stack, or AMD GPU with a compatible ROCm stack
- Sufficient host memory for CPU KV offloading (`--kv-offloading-size`)
- Access to the model weights and tokenizer

### Recommended Installation

ElasticKV is built on [vLLM](https://github.com/vllm-project/vllm) (0.15.0). Its runtime and Triton attention backend can be installed without rebuilding vLLM's native extensions. We recommend reusing the precompiled binaries from a compatible vLLM wheel and installing ElasticKV in editable mode.

Clone the repository:

```bash
git clone https://github.com/jjiantong/ElasticKV.git
cd ElasticKV
```

ElasticKV installs as the `vllm` package, so we recommend using a dedicated Python environment.

#### NVIDIA (CUDA)

```bash
conda create -n elastic-env python=3.12 -y
conda activate elastic-env
python -m pip install -U pip uv

mkdir -p _wheels
python -m pip download --only-binary=:all: --no-deps "vllm==0.15.0" -d _wheels

wheel=( "$PWD"/_wheels/vllm-0.15.0-*.whl )
SETUPTOOLS_SCM_PRETEND_VERSION=0.15.0 VLLM_USE_PRECOMPILED=1 \
  VLLM_PRECOMPILED_WHEEL_LOCATION="${wheel[0]}" \
  uv pip install --editable .
```

This reuses the native libraries from the upstream vLLM wheel while keeping the Python and Triton code in this repository editable. Make sure the wheel is compatible with your GPU and CUDA environment.

#### AMD (ROCm)

Start with a Python 3.12 environment containing compatible ROCm PyTorch, Triton, and the build dependencies listed in `requirements/build.txt`.

Obtain a vLLM 0.15.0 ROCm wheel matching your ROCm environment and GPU architecture, following the [vLLM installation guide](https://docs.vllm.ai/en/v0.15.0/getting_started/installation/gpu/).

```bash
SETUPTOOLS_SCM_PRETEND_VERSION=0.15.0 VLLM_USE_PRECOMPILED=1 \
  VLLM_PRECOMPILED_WHEEL_LOCATION=/absolute/path/to/vllm-rocm-wheel.whl \
  python -m pip install --no-build-isolation --editable .
```

The `--no-build-isolation` option allows the build process to detect the installed ROCm version of PyTorch.

### Building from Source (Optional)

A full source build is only needed if you modify the native extensions or cannot obtain a compatible precompiled wheel. Prepare the compiler toolchain and build dependencies according to the [vLLM installation guide](https://docs.vllm.ai/en/v0.15.0/getting_started/installation/gpu/), then run:

```bash
unset VLLM_PRECOMPILED_WHEEL_LOCATION
SETUPTOOLS_SCM_PRETEND_VERSION=0.15.0 VLLM_USE_PRECOMPILED=0 \
  python -m pip install --no-build-isolation --editable .
```

### Verify Installation

```bash
python -c "import vllm; print(vllm.__version__); print(vllm.__file__)"
```

The command should report version 0.15.0 and a package path pointing to your ElasticKV checkout.

## Quick Start

### 1. Start an ElasticKV Server

Use two terminals on the same GPU host. Activate the installed environment in both terminals.

Start the server in the first terminal:

```bash
mkdir -p logs
ELASTICKV_CLOSED_LOOP_DEBUG=1 ELASTICKV_BASE_EXPOSURE_STATS=1 \
  bash scripts/benchmarks/elastickv.sh serve 2>&1 | tee logs/server.log
```

By default, the example serves `meta-llama/Llama-3.1-8B-Instruct` on port 8000, with a 6 GiB GPU KV cache budget and 16 GiB of CPU KV backing. To use a different model, set `MODEL` to its model ID or local path in both terminals.

To enable ElasticKV in your own `vllm serve` command, use the following options:

```bash
--dtype half \
--kv-cache-dtype auto \
--attention-backend ELASTIC_TRITON_ATTN \
--kv-offloading-backend native \
--kv-offloading-size 16 \
--no-enable-prefix-caching \
--disable-hybrid-kv-cache-manager
```

### 2. Run a Serving Benchmark

Once the server is ready, run the following in the second terminal:

```bash
bash scripts/benchmarks/elastickv.sh bench
```

This example uses randomly generated inputs and sends 16 requests with up to 4 concurrent requests, targeting 1024 input tokens and 128 output tokens per request. No external benchmark dataset is required. Check that the requests complete successfully. 

## Running Under KV Cache Pressure

ElasticKV activates mixed-fidelity execution when GPU KV cache capacity becomes insufficient. To exercise this behavior, increase the workload after the initial benchmark completes:

```bash
start=$(wc -l < logs/server.log)

INPUT_LEN=4096 OUTPUT_LEN=1024 MAX_CONCURRENCY=11 NUM_PROMPTS=33 \
  bash scripts/benchmarks/elastickv.sh bench
```

### Configurable Parameters

The example scripts support the following environment variables:

| Parameter | Default | Description |
| --- | --- | --- |
| `MODEL` | `meta-llama/Llama-3.1-8B-Instruct` | Model ID or local model path. |
| `KV_CACHE_MEMORY_BYTES` | `6442450944` | GPU KV cache budget in bytes (6 GiB). |
| `KV_OFFLOAD_GB` | `16` | CPU KV offloading budget in GiB. |
| `MAX_MODEL_LEN` | `32768` | Maximum sequence length. |
| `INPUT_LEN` | `1024` | Target input length. |
| `OUTPUT_LEN` | `128` | Target output length. |
| `MAX_CONCURRENCY` | `4` | Maximum number of concurrent requests. |
| `NUM_PROMPTS` | `16` | Total number of benchmark requests. |

For example, to use a 20 GiB GPU KV cache budget:

```bash
KV_CACHE_MEMORY_BYTES=21474836480 KV_OFFLOAD_GB=32 \
  bash scripts/benchmarks/elastickv.sh serve
```

Restart the server when changing server-side parameters. Ensure sufficient GPU memory for model weights and runtime allocations, and sufficient host memory for CPU KV backing.

## Evaluation

The repository provides the ElasticKV runtime and the baseline implementations used in our evaluation.

| Branch | Description |
| --- | --- |
| [`main`](https://github.com/jjiantong/ElasticKV/tree/main) | ElasticKV with mixed-fidelity KV management and execution. |
| [`vllm-baseline`](https://github.com/jjiantong/ElasticKV/tree/vllm-baseline) | vLLM baseline implementations for serving performance evaluation. |
| [`baseline-static-fp8-fig4`](https://github.com/jjiantong/ElasticKV/tree/baseline-static-fp8-fig4) | Optimized static FP8 baseline with a Triton attention backend for backend-matched comparisons. |
| [`all-base`](https://github.com/jjiantong/ElasticKV/tree/all-base) | BASE-fidelity reference implementation for generation quality evaluation. |

The `all-base` branch reproduces BASE numerical fidelity using 16-bit KV storage. It is intended for quality evaluation rather than measuring the memory savings of ElasticKV.

When switching between implementations, we recommend using separate Python environments and installing the corresponding branch.

## Supported Configurations

ElasticKV currently supports:

- Decoder-only models using standard paged KV caches and decoder self-attention.
- FP16 model execution and target KV representation.
- NVIDIA CUDA and AMD ROCm platforms with the `ELASTIC_TRITON_ATTN` backend.
- Single-GPU execution and single-node tensor parallelism (TP).
- Internal multiprocessing data parallelism (DP).

Each DP replica maintains its own CPU KV offloading budget, shared across its TP ranks.

The current implementation does not support static FP8 KV caches within the ElasticKV runtime, MLA, prefix caching, hybrid KV cache management, the V2 model runner, pipeline parallelism, context parallelism, expert parallelism, or EPLB.

## Citation

If you find ElasticKV useful in your research, please cite our paper:

```bibtex
@article{jiang2026does,
  title={Does Execution Require Target KV Fidelity? A Mixed-Fidelity KV Runtime for LLM Serving},
  author={Jiang, Jiantong and Yang, Yue and Yang, Peiyu and Liu, Feng},
  journal={arXiv preprint arXiv:2609.33536},
  year={2026}
}
```