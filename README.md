# ElasticKV

Official implementation of our paper (**ICLR 2027**):

> **[Does Execution Require Target KV Fidelity? A Mixed-Fidelity KV Runtime for LLM Serving](https://arxiv.org/abs/2609.33536)**

## Static FP8 Baseline

This branch provides the optimized static FP8 baseline used in our backend-matched performance comparison with ElasticKV.

The implementation uses an FP8 (E4M3) KV cache with a dedicated Triton attention backend (`STATIC_FP8_TRITON`) and FP16 model execution.

For the ElasticKV implementation, please refer to the [main branch](https://github.com/jjiantong/ElasticKV/tree/main).

## Installation

Clone this branch:

```bash
git clone -b baseline-static-fp8-fig4 https://github.com/jjiantong/ElasticKV.git
cd ElasticKV
```

Follow the [NVIDIA installation instructions](https://github.com/jjiantong/ElasticKV/tree/main#nvidia-cuda) in the main branch. We recommend using a separate Python environment for each branch.

## Quick Start

### 1. Start a Server

```bash
bash scripts/benchmarks/static_fp8.sh serve
```

By default, the example serves `meta-llama/Llama-3.1-8B-Instruct` on port 8000 with a 6 GiB GPU KV cache budget.

### 2. Run a Serving Benchmark

Once the server is ready, run the following in a second terminal using the same environment:

```bash
bash scripts/benchmarks/static_fp8.sh bench
```

The benchmark uses randomly generated inputs and sends 16 requests with up to 4 concurrent requests, targeting 1024 input tokens and 128 output tokens per request.

## Citation

If you find ElasticKV useful in your research, please refer to our [citation](https://github.com/jjiantong/ElasticKV/tree/main#citation).
