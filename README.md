# ElasticKV

ElasticKV is a library for LLM inference and serving, which is built upon [vLLM](https://github.com/vllm-project/vllm) (0.15.0).
The current implementation extends vLLM with an ElasticKV-specific scheduler/KV-management path and a Triton attention backend that can execute with a mixture of full-precision and base-precision KV blocks under memory pressure.


## What is implemented

The current runtime adds the following pieces to vLLM:

- **Elastic logical KV state.** KV blocks are tracked independently from their current physical representation.
- **Base-ready execution.** A request can continue when the required KV is available at the minimum base representation instead of waiting for every KV block to be restored to full precision.
- **Pressure-triggered FULL -> BASE demotion.** The scheduler estimates an upcoming GPU KV-block shortage. Under pressure, adjacent logical blocks can be converted into a compact representation so that one physical GPU block can be released. BASE keeps the high byte of each 16-bit K/V element, packing two adjacent logical blocks into one GPU block.
- **Exact CPU backing and restore.** Native vLLM KV offloading is used as the CPU backing path so that BASE-resident data can be restored asynchronously when the exact copy is still available and there is enough GPU capacity.
- **Mixed-layout Triton attention.** `ELASTIC_TRITON_ATTN` consumes the runtime FULL/BASE metadata and executes decoder self-attention over the mixed-fidelity layout.


---

## Installation


### Requirements

- Linux
- Python 3.12
- a compatible NVIDIA CUDA or AMD ROCm stack with Triton and a matching vLLM 0.15.0 wheel
- enough host DRAM for the CPU KV-offloading buffer requested with `--kv-offloading-size`
- access to the model weights and tokenizer you plan to serve (including permission for gated models)


### Recommended installation: Python-only overlay

The current `ELASTIC_TRITON_ATTN` path does not require rebuilding vLLM's native C++/CUDA extensions. Reuse the native binaries from a vLLM wheel and install this repository in editable mode.

Use a Git checkout of this repository. Run the commands below from its root. The package installs as `vllm`, so use a dedicated environment. Set the base version explicitly because the fork may lack upstream release tags.

#### NVIDIA

```bash
conda create -n elastic-env python=3.12 -y
conda activate elastic-env
python -m pip install -U uv pip

mkdir -p _wheels
python -m pip download --only-binary=:all: --no-deps "vllm==0.15.0" -d _wheels
wheel=( "$PWD"/_wheels/vllm-0.15.0-*.whl )
SETUPTOOLS_SCM_PRETEND_VERSION=0.15.0 VLLM_USE_PRECOMPILED=1 \
  VLLM_PRECOMPILED_WHEEL_LOCATION="${wheel[0]}" uv pip install --editable .
```

This uses the compiled libraries from the upstream wheel while keeping the Python/Triton source in this checkout editable.

#### AMD ROCm

The ROCm platform registers `ELASTIC_TRITON_ATTN`. Start with a Python 3.12 environment containing compatible ROCm PyTorch, Triton and the build dependencies in `requirements/build.txt`. Keep the ROCm build of PyTorch. Obtain a **vLLM 0.15.0 ROCm wheel** for the same stack and GPU architecture following the [upstream installation guide](https://docs.vllm.ai/en/v0.15.0/getting_started/installation/gpu/).

```bash
SETUPTOOLS_SCM_PRETEND_VERSION=0.15.0 VLLM_USE_PRECOMPILED=1 \
  VLLM_PRECOMPILED_WHEEL_LOCATION=/absolute/path/to/the-vllm-0.15.0-rocm-wheel.whl \
  python -m pip install --no-build-isolation --editable .
```

Disabling build isolation lets `setup.py` detect the installed ROCm PyTorch via `torch.version.hip`.

### When is a full source build needed?

Build native extensions if you change the compiled code under `csrc/` or lack a compatible wheel. With the matching compiler toolchain and build dependencies installed, run the following from a clean checkout.

```bash
unset VLLM_PRECOMPILED_WHEEL_LOCATION
SETUPTOOLS_SCM_PRETEND_VERSION=0.15.0 VLLM_USE_PRECOMPILED=0 \
  python -m pip install --no-build-isolation --editable .
```

## Quick Start (First Example)

### 1. Start an ElasticKV server

Use two terminals on the same GPU host. In each, activate the installed environment (e.g. `conda activate elastic-env`) and work from the checkout root. The example defaults to `meta-llama/Llama-3.1-8B-Instruct` on port 8000. To use another chat model, set `MODEL` to its ID or absolute path in **both** terminals. The client also needs the tokenizer and chat template.

```bash
mkdir -p logs
ELASTICKV_CLOSED_LOOP_DEBUG=1 bash scripts/benchmarks/elastickv.sh serve 2>&1 | tee logs/server.log
```

The [example](scripts/benchmarks/elastickv.sh) runs `vllm serve` on loopback. To enable ElasticKV in your own server command, use these settings together.

```text
--dtype half --kv-cache-dtype auto --attention-backend ELASTIC_TRITON_ATTN
--kv-offloading-backend native --kv-offloading-size 16
--no-enable-prefix-caching --disable-hybrid-kv-cache-manager
```

The example budgets 6 GiB for GPU KV (`KV_CACHE_MEMORY_BYTES=6442450944`) and requests 16 GiB of host memory for exact KV backing (`KV_OFFLOAD_GB=16`). Leave room for weights, activations, runtime allocations and other host processes. The GPU KV budget must fit at least one sequence of `MAX_MODEL_LEN` tokens (default 32768). Restart the server after changing these settings.

Use decoder self-attention with standard paged 16-bit KV. The runtime rejects FP8 KV, MLA, the V2 model runner, pipeline/context parallelism, expert parallelism and EPLB. Single-node tensor parallelism and internal multiprocessing data parallelism are supported. Each DP replica has its own CPU budget shared across its TP ranks.

### 2. Run a small synthetic serving benchmark

Once the server is ready, run this in the second terminal.

```bash
bash scripts/benchmarks/elastickv.sh bench
```

This calls `vllm bench serve` with the random dataset and the OpenAI chat endpoint. It sends 16 prompts with up to 4 concurrent requests, targeting 1024 input and 128 output tokens. No benchmark dataset is required. Check for successful requests and zero failures. A successful low-pressure run can use FULL KV throughout.

---

## Exercising the ElasticKV path

Wait for the first run to drain, then increase the working set. The first command records the log offset so the measurement excludes earlier requests. Keep the server running and avoid unrelated traffic.

```bash
start=$(wc -l < logs/server.log)
INPUT_LEN=4096 OUTPUT_LEN=1024 MAX_CONCURRENCY=11 NUM_PROMPTS=33 \
  bash scripts/benchmarks/elastickv.sh bench
```

### Confirm that requests used BASE

The example sets `ELASTICKV_BASE_EXPOSURE_STATS=1` **before server startup**. At INFO level, the scheduler emits `[ElasticKV][QualityExposure]` when its running and waiting queues become empty. Wait for the workload to drain and the summary to appear, then inspect just this run.

```bash
tail -n "+$((start + 1))" logs/server.log > logs/pressure.log
grep -F -e '[ElasticKV][QualityExposure]' -e '[ElasticKV][RunSummary]' logs/pressure.log
python scripts/benchmarks/summarize_exposure.py logs/pressure.log
```

- **BASE was visible to attention** when `global_base_visible_pairs > 0` and `global_total_visible_pairs > 0`. The counters sum visible logical block pairs over scheduled requests and steps, so a pair can count more than once. The helper sums the integer counts across all intervals and replicas before dividing. Its `base_ratio` is the fraction of visible pairs in BASE. A final zero window can follow a positive one.
- With `ELASTICKV_CLOSED_LOOP_DEBUG=1`, `[ElasticKV][RunSummary]` also reports `hotpath_demotion_freed_blocks_sum` (blocks actually released), `base_ready_steps` and `restore_pairs_completed_sum`. A predicted shortage alone does not establish demotion. Restores depend on spare blocks and available backing.
- A positive denominator with zero BASE pairs means no exposure was observed. For missing summaries or a zero denominator, check the server environment, logging level, completed requests and queue drain. The helper rejects an empty or invalid measurement.

The scheduler can demote complete historical pairs with valid CPU copies. It protects the first and most recent pairs. Pressure depends on model shape and overlapping requests. Increase concurrency or output length gradually, or restart with a smaller GPU KV budget. Keep the input, chat template and requested output within the context limit. Extreme pressure can cause preemption or failed requests. Check the client's failure count before interpreting exposure.

For reference, the larger **A100-style research configuration** used a 20 GiB GPU KV budget, 256 GiB CPU backing, 600 prompts and concurrency 36. Use it only on a suitably provisioned host. The same two commands accept these overrides.

```bash
# Terminal 1, after stopping the earlier server
KV_CACHE_MEMORY_BYTES=21474836480 KV_OFFLOAD_GB=256 bash scripts/benchmarks/elastickv.sh serve
# Terminal 2
INPUT_LEN=4096 OUTPUT_LEN=1024 MAX_CONCURRENCY=36 NUM_PROMPTS=600 \
  bash scripts/benchmarks/elastickv.sh bench
```

### Optional LongBench v1 quality evaluation

Use a Git checkout with Hugging Face access to the dataset and model. Restart the server with the [pinned revision](configs/quality/longbench/models/llama31_8b_instruct.yaml) and the default port and context length.

```bash
# Terminal 1
rev=0e9e39f249a16976918f6564b8830bc894c89659
MODEL=meta-llama/Llama-3.1-8B-Instruct bash scripts/benchmarks/elastickv.sh serve \
  --revision "$rev" --tokenizer-revision "$rev"

# Terminal 2
python -m pip install -r scripts/quality/longbench/requirements.txt
python -m scripts.quality.longbench.run_suite \
  --config configs/quality/longbench/experiment_full_21.yaml \
  --model llama31_8b_instruct --mode elastickv --tasks 2wikimqa
```

Read `tasks[0].score` (QA F1, 0–100) in `metrics.json` under the printed `run_dir`. The client sends one request at a time. `--mode` labels the server, so check its log separately for BASE exposure.

---

## Repository layout

The following files connect the scheduler to the worker and attention backend.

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

vllm/v1/engine/elastic_demotion.py
    Topology validation and replica-local two-phase TP demotion.

vllm/distributed/kv_transfer/kv_connector/v1/offloading_connector.py
    Native CPU backing, restore submission and completion handling.

scripts/benchmarks/
    Server and random workload example, exposure summary and client provenance.

scripts/evaluation/summarize_runtime_overhead_profile.py
    Offline summary for the optional runtime overhead profiler.

scripts/quality/longbench/ and configs/quality/longbench/
    LongBench v1 preparation, external-server evaluation and scoring.

tests/regression/ and tests/quality/longbench/
    Runtime and evaluation tests, including GPU-specific contract checks.
```

For a small CPU-only check with pytest installed, run the following.

```bash
python -m pytest -q tests/regression/test_per_request_exposure_cpu.py \
  tests/regression/test_summarize_exposure.py tests/regression/test_elastic_tp_dp_topology.py
```

See [LICENSE](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md).
