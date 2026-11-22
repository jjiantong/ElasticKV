#!/usr/bin/env python3
"""Small E1-B entry point: existing vLLM server/client, shared JSON config.

Default is a side-effect-free dry-run. Serving and bench each require explicit
--allow-gpu-execution. Run them in separate terminals; stop serving with Ctrl-C.
No GPU selection, resource allocation, metric redefinition, or matrix runner.
"""

import argparse
import datetime
import hashlib
import json
import math
import os
import re
import shlex
import signal
import subprocess
import sys
import urllib.request
from pathlib import Path

from run_static_fp8_triton import ROOT, inspect_binding, runtime_environment

BACKENDS = ("STATIC_FP8_TRITON", "FLASHINFER")
DEFAULTS = {
    "served_model_name": "fp8-e1b",
    "host": "127.0.0.1",
    "port": 8000,
    "kv_cache_memory_bytes": 21474836480,
    "block_size": 16,
    "max_model_len": 32768,
    "seed": 0,
    "max_num_seqs": None,
    "max_num_batched_tokens": None,
    "enable_chunked_prefill": True,
    "enforce_eager": False,
    "max_concurrency": 40,
    "input_len": 4096,
    "output_len": 1024,
    "num_prompts": 600,
    "num_warmups": 0,
    "default_chat_template_kwargs": None,
}
SOURCE_FILES = (
    "tools/run_static_fp8_e1b.py",
    "tools/run_static_fp8_triton.py",
    "tools/static_fp8_runtime/sitecustomize.py",
    "vllm/v1/attention/backends/registry.py",
    "vllm/v1/attention/backends/static_fp8_triton.py",
    "vllm/v1/attention/backends/triton_attn.py",
    "vllm/v1/attention/backends/flashinfer.py",
    "vllm/v1/attention/ops/static_fp8.py",
    "vllm/v1/attention/ops/triton_unified_attention.py",
    "vllm/attention/layer.py",
    "vllm/benchmarks/serve.py",
    "vllm/benchmarks/datasets.py",
    "vllm/engine/arg_utils.py",
    "vllm/config/scheduler.py",
    "vllm/config/cache.py",
)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def load_config(path):
    raw = json.loads(path.read_text())
    if not isinstance(raw, dict) or set(raw) - {*DEFAULTS, "model"}:
        raise ValueError("Config must be an object with only documented keys")
    if not isinstance(raw.get("model"), str) or not raw["model"].strip():
        raise ValueError("Config requires a local model directory in 'model'")
    config = {**DEFAULTS, **raw}
    model = Path(config["model"]).expanduser()
    config["model"] = str(
        (model if model.is_absolute() else path.parent / model).resolve()
    )
    for name, default in DEFAULTS.items():
        value = config[name]
        if name == "default_chat_template_kwargs":
            if value is not None and not isinstance(value, dict):
                raise ValueError(
                    "default_chat_template_kwargs must be an object or null"
                )
            continue
        if name in ("max_num_seqs", "max_num_batched_tokens") and value is None:
            continue
        if isinstance(default, bool):
            if type(value) is not bool:
                raise ValueError(f"{name} must be a boolean")
        elif isinstance(default, int) or default is None:
            minimum = 0 if name in ("seed", "num_warmups") else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        elif not isinstance(value, str) or not value or value.startswith("-"):
            raise ValueError(f"Invalid {name}")
    if not 1 <= config["port"] <= 65535 or config["block_size"] not in (
        16,
        32,
        64,
        128,
    ):
        raise ValueError("Invalid port or block_size (16/32/64/128)")
    if config["host"] not in ("127.0.0.1", "localhost"):
        raise ValueError("This local E1-B entry point requires a loopback host")
    if config["input_len"] + config["output_len"] > config["max_model_len"]:
        raise ValueError(
            "Workload lengths exceed max_model_len (also allow chat-template overhead)"
        )
    return config


def build_plan(args, *, config=None):
    # The sweep's CPU preview already has its generated config in memory.
    if config is None:
        config = load_config(args.config.resolve())
    directory = args.run_dir.resolve()
    environment = runtime_environment(args.wheel_package)
    environment.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    binding = inspect_binding(args.wheel_package)
    launcher = [
        sys.executable,
        "-B",
        str(ROOT / "tools/run_static_fp8_triton.py"),
        "--wheel-package",
        str(args.wheel_package.resolve()),
        "--allow-gpu-execution",
        "--",
    ]
    if args.stage == "serve":
        command = [
            "serve",
            config["model"],
            "--served-model-name",
            config["served_model_name"],
            "--dtype",
            "half",
            "--kv-cache-dtype",
            "fp8",
            "--attention-backend",
            args.backend,
            "--generation-config",
            "vllm",
            "--no-enable-prefix-caching",
            "--disable-hybrid-kv-cache-manager",
            "--cpu-offload-gb",
            "0",
        ]
        for name in (
            "host",
            "port",
            "kv_cache_memory_bytes",
            "block_size",
            "max_model_len",
            "seed",
            "max_num_seqs",
            "max_num_batched_tokens",
        ):
            if config[name] is not None:
                command += ["--" + name.replace("_", "-"), str(config[name])]
        command += [
            "--enable-chunked-prefill"
            if config["enable_chunked_prefill"]
            else "--no-enable-chunked-prefill"
        ]
        if config["default_chat_template_kwargs"] is not None:
            command += [
                "--default-chat-template-kwargs",
                json.dumps(config["default_chat_template_kwargs"]),
            ]
        if config["enforce_eager"]:
            command += ["--enforce-eager"]
    else:
        command = [
            "bench",
            "serve",
            "--backend",
            "openai-chat",
            "--model",
            config["model"],
            "--tokenizer",
            config["model"],
            "--served-model-name",
            config["served_model_name"],
            "--endpoint",
            "/v1/chat/completions",
            "--base-url",
            f"http://{config['host']}:{config['port']}",
            "--dataset-name",
            "random",
            "--random-range-ratio",
            "0.0",
            "--request-rate",
            "inf",
            "--percentile-metrics",
            "ttft,tpot",
            "--metric-percentiles",
            "90",
            "--ignore-eos",
            "--save-result",
            "--result-dir",
            str(directory),
            "--result-filename",
            "result.json",
        ]
        for field, option in (
            ("max_concurrency", "max-concurrency"),
            ("input_len", "random-input-len"),
            ("output_len", "random-output-len"),
            ("num_prompts", "num-prompts"),
            ("num_warmups", "num-warmups"),
            ("seed", "seed"),
        ):
            command += ["--" + option, str(config[field])]
    recorded_env = {
        name: value
        for name, value in environment.items()
        if name.startswith("STATIC_FP8_")
        or name
        in (
            "PYTHONPATH",
            "PATH",
            "PYTHONNOUSERSITE",
            "PYTHONDONTWRITEBYTECODE",
            "CUDA_VISIBLE_DEVICES",
            "VLLM_BENCHMARK_CUDA_TIMING",
            "VLLM_KV_CACHE_LAYOUT",
            "HF_HUB_OFFLINE",
            "TRANSFORMERS_OFFLINE",
        )
    }
    return {
        "stage": args.stage,
        "backend": args.backend,
        "config": config,
        "config_path": str(args.config.resolve()),
        "comparison_id": sha256(json.dumps(config, sort_keys=True).encode()),
        "argv": launcher + command,
        "shell_command": shlex.join(launcher + command),
        "run_dir": str(directory),
        "log": str(directory / f"{args.stage}.log"),
        "binding": binding,
        "environment": recorded_env,
        "source_sha256": {
            rel: sha256((ROOT / rel).read_bytes()) for rel in SOURCE_FILES
        },
        "git_status": subprocess.check_output(
            ["git", "--no-optional-locks", "-C", str(ROOT), "status", "--porcelain=v1"],
            text=True,
        ),
        "dry_run": not args.allow_gpu_execution,
        "scheduler_note": (
            "null scheduler limits use shared vLLM defaults; inspect engine logs"
        ),
    }, environment


def write_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def check_server(plan):
    directory = Path(plan["run_dir"])
    saved = json.loads((directory / "serve.json").read_text())
    for field in (
        "backend",
        "comparison_id",
        "source_sha256",
        "binding",
        "environment",
    ):
        if saved[field] != plan[field]:
            raise ValueError(
                f"Serving manifest differs in {field}; "
                "use its exact config/source/environment"
            )
    os.kill(int((directory / "serve.pid").read_text()), 0)
    config = plan["config"]
    base = f"http://{config['host']}:{config['port']}"
    with urllib.request.urlopen(base + "/health", timeout=5) as response:
        if response.status != 200:
            raise ValueError("Server is not healthy")
    with urllib.request.urlopen(base + "/v1/models", timeout=5) as response:
        ids = {model["id"] for model in json.load(response)["data"]}
    if config["served_model_name"] not in ids:
        raise ValueError("Server model name does not match the serving manifest")
    log = (directory / "serve.log").read_text(errors="replace")
    identity = (
        r"Using (?:AttentionBackendEnum\.)?" + re.escape(plan["backend"]) + r" backend"
    )
    if not re.search(identity, log) or str(ROOT / "vllm/__init__.py") not in log:
        raise ValueError("Serving log lacks the requested backend/worktree identity")
    if (
        plan["backend"] == "STATIC_FP8_TRITON"
        and "STATIC_FP8_TRITON: FP16 Q/output" not in log
    ):
        raise ValueError("Serving log lacks the custom implementation identity")


def stop_owned_process(process):
    # Only signal the process group we created, never a PID read from disk.
    for sig, timeout in (
        (signal.SIGINT, 120),
        (signal.SIGTERM, 10),
        (signal.SIGKILL, 10),
    ):
        if process.poll() is not None:
            break
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            break
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            continue


def run_logged(plan, environment):
    # The launcher itself starts without an inherited sitecustomize; its exec
    # then installs the existing source/wheel hook in the CLI and every worker.
    outer = environment.copy()
    outer.pop("STATIC_FP8_TRITON_RUNTIME", None)
    outer["PYTHONPATH"] = str(ROOT)
    directory = Path(plan["run_dir"])
    with Path(plan["log"]).open("x") as log:
        process = subprocess.Popen(
            plan["argv"],
            cwd=directory,
            env=outer,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

        def interrupt(signum, frame):
            raise KeyboardInterrupt

        previous = signal.signal(signal.SIGTERM, interrupt)
        try:
            if plan["stage"] == "serve":
                with (directory / "serve.pid").open("x") as stream:
                    stream.write(str(process.pid))
            return process.wait()
        except KeyboardInterrupt:
            return 130
        finally:
            stop_owned_process(process)
            signal.signal(signal.SIGTERM, previous)


def valid_result(result, expected_requests):
    # Retain the existing vLLM metric definitions; only check completeness.
    required = (
        "native_preempt_count",
        "duration",
        "output_throughput",
        "mean_ttft_ms",
        "p90_ttft_ms",
        "mean_tpot_ms",
        "p90_tpot_ms",
    )
    return (
        result.get("completed") == expected_requests
        and result.get("failed") == 0
        and all(
            type(result.get(name)) in (int, float)
            and math.isfinite(result[name])
            and result[name] >= 0
            for name in required
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("serve", "bench"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--backend", choices=BACKENDS, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--wheel-package",
        type=Path,
        default=Path(sys.prefix)
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages/vllm",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--allow-gpu-execution", action="store_true")
    args = parser.parse_args()
    try:
        plan, environment = build_plan(args)
        print(json.dumps(plan, indent=2), flush=True)
        if not args.allow_gpu_execution:
            return 0
        if not (Path(plan["config"]["model"]) / "config.json").is_file():
            raise ValueError(
                "Execution requires an existing local model directory with config.json"
            )
        directory = Path(plan["run_dir"])
        if args.stage == "bench":
            check_server(plan)
            if (directory / "result.json").exists():
                raise ValueError(
                    "result.json already exists; use a fresh run directory"
                )
        directory.mkdir(parents=True, exist_ok=True)
        for name in (
            f"{args.stage}.json",
            f"{args.stage}.log",
            f"{args.stage}_status.json",
        ):
            if (directory / name).exists():
                raise ValueError(f"Refusing to overwrite {directory / name}")
        if args.stage == "serve" and (directory / "serve.pid").exists():
            raise ValueError("serve.pid exists; use a fresh run directory")
        plan["started_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        write_json(directory / f"{args.stage}.json", plan)
        code = run_logged(plan, environment)
        result_valid = None
        if args.stage == "bench" and code == 0:
            result = json.loads((directory / "result.json").read_text())
            result_valid = valid_result(result, plan["config"]["num_prompts"])
            if not result_valid:
                code = 1
                print(
                    "error: benchmark result has failed/missing requests or "
                    "missing/non-finite E1-B metrics; "
                    "inspect result.json and bench.log",
                    file=sys.stderr,
                )
        write_json(
            directory / f"{args.stage}_status.json",
            {"exit_code": code, "result_valid": result_valid},
        )
        return code if code >= 0 else 128 - code
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
