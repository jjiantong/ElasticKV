# ElasticKV

Official implementation of our paper (**ICLR 2027**):

> **[Does Execution Require Target KV Fidelity? A Mixed-Fidelity KV Runtime for LLM Serving](https://arxiv.org/abs/2609.33536)**

## vLLM Baselines

This branch provides the vLLM baselines used in our serving performance evaluation:

- **Full-GPU:** Keeps the KV cache on GPU without CPU KV offloading.
- **Exact-offload:** Uses native vLLM CPU KV offloading while preserving full KV fidelity.

Both baselines use FP16 KV caches and the Triton attention backend.

For the ElasticKV implementation, please refer to the [main branch](https://github.com/jjiantong/ElasticKV/tree/main).

## Installation

Clone this branch:

```bash
git clone -b vllm-baseline https://github.com/jjiantong/ElasticKV.git
cd ElasticKV
```

Follow the [installation instructions](https://github.com/jjiantong/ElasticKV/tree/main#installation) in the main branch, skipping the repository cloning step. We recommend using a separate Python environment for each branch.

## Quick Start

### 1. Start a Server

Choose one of the following baselines.

**Full-GPU:**

```bash
bash scripts/benchmarks/baseline.sh full-gpu
```

**Exact-offload:**

```bash
bash scripts/benchmarks/baseline.sh exact-offload
```

By default, both configurations serve `meta-llama/Llama-3.1-8B-Instruct` on port 8000 with a 6 GiB GPU KV cache budget. Exact-offload additionally uses 16 GiB of CPU KV backing.

### 2. Run a Serving Benchmark

Once the server is ready, run the following in a second terminal using the same environment:

```bash
bash scripts/benchmarks/baseline.sh bench
```

The benchmark uses randomly generated inputs and sends 16 requests with up to 4 concurrent requests, targeting 1024 input tokens and 128 output tokens per request.

## Citation

If you find ElasticKV useful in your research, please refer to our [citation](https://github.com/jjiantong/ElasticKV/tree/main#citation).
