# ElasticKV

Official implementation of our paper (**ICLR 2027**):

> **[Does Execution Require Target KV Fidelity? A Mixed-Fidelity KV Runtime for LLM Serving](https://arxiv.org/abs/2609.33536)**

## All-BASE Reference

This branch provides the All-BASE reference implementation used in our generation quality evaluation.

It reproduces the numerical fidelity of ElasticKV's BASE representation by zeroing the lower eight bits of each FP16 KV value when writing to the KV cache.

The implementation retains 16-bit KV storage and is intended for evaluating generation quality. It does not reproduce the memory savings of ElasticKV.

For the ElasticKV implementation, please refer to the [main branch](https://github.com/jjiantong/ElasticKV/tree/main).

## Installation

Clone this branch:

```bash
git clone -b all-base https://github.com/jjiantong/ElasticKV.git
cd ElasticKV
```

Follow the [installation instructions](https://github.com/jjiantong/ElasticKV/tree/main#installation) in the main branch, skipping the repository cloning step. We recommend using a separate Python environment for each branch.

## Quick Start

Start an OpenAI-compatible server:

```bash
bash scripts/start_quick_start_server.sh
```

By default, the example serves `meta-llama/Llama-3.1-8B-Instruct` on port 8000 with a 6 GiB GPU KV cache budget.

To use a different model, specify its model ID or local path:

```bash
MODEL=/path/to/model bash scripts/start_quick_start_server.sh
```

## Citation

If you find ElasticKV useful in your research, please refer to our [citation](https://github.com/jjiantong/ElasticKV/tree/main#citation).
