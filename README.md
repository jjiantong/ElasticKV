# ElasticKV

<!-- Elastic KV Cache Streaming for Zero-Stall LLM Serving -->

---

## About

ElasticKV is a library for LLM inference and serving, which is built upon [vLLM](https://github.com/vllm-project/vllm) (0.15.0).


## Installation

(1) Create a clean enviroment and install ```uv```.
```commandline
conda create -n kv-env python=3.12 -y
conda activate kv-env
pip install -U uv
```

(2) Clone this repository.
```commandline
git clone https://github.com/jjiantong/ElasticKV.git
cd ElasticKV
```

(3) Build (**Python-only build** or **full build**). 

**Python-only build**: If you only need to change Python code, you can use Python-only build without compilation (specify the pre-compiled vLLM 0.15.0 wheel):
```commandline
mkdir -p _wheels
pip download "vllm==0.15.0" -d _wheels

VLLM_USE_PRECOMPILED=1 VLLM_PRECOMPILED_WHEEL_LOCATION="$(ls _wheels/vllm-0.15.0-*.whl | head -n 1)" uv pip install --editable .
```

**Full build**: If you want to modify C++ or CUDA code, you will need a full build with compilation. This can take quite some time:
```commandline
uv pip install -e .
```
Alternatively, you can use pre-compiled wheels for a faster initial full build, and use [incremental compilation workflow via CMake](https://docs.vllm.ai/en/latest/contributing/incremental_build/) for the subsequent changes on C++/CUDA kernels.
```commandline
mkdir -p _wheels
pip download "vllm==0.15.0" -d _wheels

VLLM_USE_PRECOMPILED=1 VLLM_PRECOMPILED_WHEEL_LOCATION="$(ls _wheels/vllm-0.15.0-*.whl | head -n 1)" uv pip install --editable . --torch-backend=auto
```

> [!WARNING]
> Prebuilt wheels may include FlashMLA, but source builds disable FlashMLA by default. To enable it, set `VLLM_BUILD_FLASHMLA=1` for pip/uv builds or pass `-DVLLM_BUILD_FLASHMLA=ON` to CMake.

## Quick Start (First Example)

(0) Make sure the `kv-env` environment is activated and your current working directory is `ElasticKV`.`

(1) Before serving your model, first prepare the ShareGPT dataset:
```commandline
mkdir data && cd data
wget -O sharegpt.json \
  https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json
```

(2) Start the OpenAI-compatible server. 
Recommended script:
```commandline
./scripts/start_quick_start_server.sh
```
Equivalent command:
```commandline
vllm serve NousResearch/Hermes-3-Llama-3.1-8B \
  --kv-offloading-size 128 \
  --disable-hybrid-kv-cache-manager
```
We enable KV cache offloading using the default `native` backend. The size of the KV cache offloading buffer is set to 128GB.

(3) Open a second terminal on the same node and run the serving benchmark.
Recommended script:
```commandline
./scripts/run_quick_start_benchmark.sh
```
Equivalent command:
```commandline
vllm bench serve \
  --backend vllm \
  --model NousResearch/Hermes-3-Llama-3.1-8B \
  --dataset-name sharegpt \
  --dataset-path data/sharegpt.json \
  --num-prompts 10
```


## More Scripts

For correctness regression checks, start the server first:
```commandline
./scripts/start_quick_start_server.sh
```

Then run the regression script in a second terminal:
```commandline
./scripts/run_correctness_regression.sh
```

By default, it will use the model `NousResearch/Hermes-3-Llama-3.1-8B` and 10 custom prompts in `data/correctness_prompts.jsonl`. The result file is saved to
`results/text_correctness/elastickv.json`.

You can also override the output filename:
```commandline
./scripts/run_correctness_regression.sh output_filename.json
```

After getting results from both vLLM 0.15.0 baseline and our edited version, run the script to compare the results:
```commandline
./scripts/run_regression_diff.sh
```

---

For efficiency checks during development, use the daily benchmark scripts:
```commandline
./scripts/start_daily_benchmark_server.sh
```
In a second terminal:
```commandline
./scripts/run_daily_benchmark.sh
```
This will use the model `meta-llama/Meta-Llama-3-8B-Instruct` and 600 prompts from the ShareGPT dataset.

You can also try:
```commandline
./scripts/run_daily_benchmark_repeat.sh -- 10
```
This will run the `run_daily_benchmark.sh` script 10 times and output the average numbers for all the output metrics.


---

To record structured scheduler-step trace, use the quick start script with `--debug` to enable the debug trace environment variables:
```commandline
./scripts/start_quick_start_server.sh --debug scheduler_steps.jsonl
```
Equivalent command:
```commandline
mkdir -p results/debug_traces

ELASTIC_KV_DEBUG=1 \
ELASTIC_KV_DEBUG_JSONL=results/debug_traces/scheduler_steps.jsonl \
vllm serve NousResearch/Hermes-3-Llama-3.1-8B \
  --kv-offloading-size 128 \
  --disable-hybrid-kv-cache-manager
```
In a second terminal:
```commandline
./scripts/run_quick_start_benchmark.sh
```
This writes the scheduler step trace to
`results/debug_traces/scheduler_steps.jsonl`.