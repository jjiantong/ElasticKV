#!/usr/bin/env bash
# Fig. 4 A100 controller: Llama/Qwen, seven concurrencies each, three repeats.
# Works within an interactive allocation or as the payload of an sbatch job.
# Default is CPU-only dry-run; never requests GPU resources or submits jobs.
# bash tools/run_static_fp8_e1b_sweep.sh --help
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON=/path/to/vllm-env/bin/python
exec env -u PYTHONPATH -u STATIC_FP8_TRITON_RUNTIME -u ELASTICKV_EVAL_BASELINE_RUNTIME \
  PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 STATIC_FP8_SWEEP_ROOT="$ROOT" \
  "$PYTHON" -B - "$@" <<'PY'
"""Allocation-local supervisor; delegates all attention and benchmark work.

Examples (existing local Hugging Face cache, results OUTSIDE every Git worktree):
  bash tools/run_static_fp8_e1b_sweep.sh --result-dir /results --dry-run
  # Future allocation only:
  bash tools/run_static_fp8_e1b_sweep.sh --result-dir /results --execute
Models: meta-llama/Llama-3.1-8B-Instruct and Qwen/Qwen3-8B, resolved strictly
offline. Override local paths with --llama-model /path and --qwen-model /path.
Exactly 42 formal STATIC_FP8_TRITON runs; scheduler limits stay at native
defaults, not the settings from max_num_seqs/free-block-reserve experiments.
Modes: full (numerical + eager + Graph + matrix), validate-only, sweep-only.
sweep-only requires previously complete validation gates for the SAME contract.
Failed/interrupted attempts are retained and retried in new attempt directories.
summary CSVs are immutable snapshots. Never automatically submits or requeues.
"""
import argparse
import csv
import datetime as dt
import errno
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
import re
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(os.environ["STATIC_FP8_SWEEP_ROOT"]).resolve()
EXPECTED_ROOT = Path("/path/to/vllm-baseline")
sys.path.insert(0, str(ROOT / "tools"))
import run_static_fp8_e1b as e1b
import run_static_fp8_triton as launch

BACKENDS = ("STATIC_FP8_TRITON",)
CONCURRENCIES = {"llama": (28, 30, 32, 34, 36, 38, 40),
                 "qwen": (26, 28, 30, 32, 34, 36, 38)}
REPETITIONS = (1, 2, 3)
MODEL_IDS = {"llama": "meta-llama/Llama-3.1-8B-Instruct", "qwen": "Qwen/Qwen3-8B"}
MATRIX = tuple((model, c, rep, backend) for model, points in CONCURRENCIES.items()
               for c in points for rep in REPETITIONS for backend in BACKENDS)
METRICS = ("duration", "output_throughput", "mean_ttft_ms", "p90_ttft_ms",
           "mean_tpot_ms", "p90_tpot_ms", "native_preempt_count", "wall_seconds")
LEGACY_MODEL_CACHE = Path("/path/to/hf_cache/hub")
RUN_ARTIFACTS = ("config.json", "serve.json", "serve.log", "serve_status.json",
                 "bench.json", "bench.log", "bench_status.json", "result.json")
WHEEL = Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages/vllm"
SESSION = None
STOP = False
CHILDREN = {}       # Only Popen handles created by this supervisor.
INNER_GROUPS = {}   # Verified direct children of our serving wrapper.
DEADLINE = math.inf
SUMMARY_NUMBER = 0


class Interrupted(RuntimeError):
    pass


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def git(*args):
    return subprocess.check_output(["git", "--no-optional-locks", "-C", str(ROOT), *args], text=True).strip()


def signal_stop(signum, frame):
    global STOP
    STOP = True  # Poll loops stop admitting work and unwind through cleanup.


def check_time():
    if STOP or time.time() >= DEADLINE - args.reserve_seconds:
        raise Interrupted("signal or allocation time reserve reached")


def port_free():
    with socket.socket() as sock:
        # Match vLLM create_server_socket: TIME_WAIT after an owned server's
        # graceful shutdown must not be mistaken for a live listener.
        # Deliberately omit SO_REUSEPORT: never share an active server's port.
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", args.port))
        sock.listen(1)


def wait_port_free(timeout=30):
    until = time.monotonic() + timeout
    while True:
        try:
            port_free()
            return
        except OSError as error:
            if error.errno != errno.EADDRINUSE:
                raise
            if time.monotonic() >= until:
                raise OSError(errno.EADDRINUSE,
                    f"127.0.0.1:{args.port} still unavailable after {timeout}s; "
                    "no unrelated process was terminated") from error
            time.sleep(min(0.2, max(0, until - time.monotonic())))


def own_inner(wrapper, directory):
    """Never trust a saved PID without checking its parent and process group."""
    if wrapper.pid in INNER_GROUPS:
        return
    try:
        pid = int((directory / "serve.pid").read_text())
        stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        if int(stat[1]) == wrapper.pid and os.getpgid(pid) == pid:
            INNER_GROUPS[wrapper.pid] = pid
    except (OSError, ValueError):
        pass


def stop_child(process, directory=None, emergency=False):
    if directory is not None:
        own_inner(process, directory)
    forced = False
    if process.poll() is None:
        try:
            # Serving wrapper relays TERM to its independently owned server group.
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        until = time.monotonic() + (15 if emergency else 145)
        while process.poll() is None and time.monotonic() < until:
            if STOP or time.time() >= DEADLINE - 30:
                until = min(until, time.monotonic() + 10)
            time.sleep(0.25)
    if process.poll() is None:
        forced = True
        # Verified live descendant group; never signal a PID obtained only from disk.
        inner = INNER_GROUPS.get(process.pid)
        if inner is not None:
            try:
                stat = Path(f"/proc/{inner}/stat").read_text().rsplit(")", 1)[1].split()
                if int(stat[1]) == process.pid and os.getpgid(inner) == inner:
                    os.killpg(inner, signal.SIGKILL)
            except (OSError, ValueError):
                pass
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    process.wait(timeout=10)
    CHILDREN.pop(process.pid, None)
    return not forced


def spawn(command, log):
    # File handle is also held by the child; close our copy immediately.
    with log.open("x") as stream:
        process = subprocess.Popen(command, cwd=ROOT, stdout=stream,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    CHILDREN[process.pid] = process
    return process


def wait_child(process, timeout):
    until = time.monotonic() + timeout
    while process.poll() is None:
        check_time()
        if time.monotonic() >= until:
            raise TimeoutError(f"child timeout after {timeout}s")
        time.sleep(0.5)
    code = process.wait()
    CHILDREN.pop(process.pid, None)
    return code


def config_for(concurrency, smoke=None, model_key="llama"):
    config = {**e1b.DEFAULTS, "model": str(args.models[model_key]), "port": args.port,
              "max_concurrency": concurrency}
    if model_key == "qwen":
        config["default_chat_template_kwargs"] = {"enable_thinking": False}
    if smoke:
        config.update(input_len=128, output_len=32, num_prompts=4,
                      enforce_eager=smoke == "eager")
    return config


def runner_args(stage, backend, config, directory, execute):
    return [sys.executable, "-B", str(ROOT / "tools/run_static_fp8_e1b.py"), stage,
            "--config", str(config), "--backend", backend, "--run-dir", str(directory),
            "--allow-gpu-execution" if execute else "--dry-run"]


def plan_args(stage, backend, directory):
    return SimpleNamespace(config=directory / "config.json", backend=backend,
                           run_dir=directory, stage=stage, wheel_package=WHEEL,
                           allow_gpu_execution=True)


def complete(directory, config, backend):
    """Re-check files and hashes, not just a SUCCESS marker, on every resume."""
    try:
        status = read_json(directory / "status.json")
        if status["status"] != "SUCCESS" or status["contract_id"] != CONTRACT_ID:
            return False
        if read_json(directory / "config.json") != config:
            return False
        if not set(RUN_ARTIFACTS).issubset(status["files"]):
            return False
        for rel, sha in status["files"].items():
            if digest((directory / rel).read_bytes()) != sha:
                return False
        bench = read_json(directory / "bench_status.json")
        serving = read_json(directory / "serve_status.json")
        plan = read_json(directory / "bench.json")
        result = read_json(directory / "result.json")
        return (bench["exit_code"] == 0 and bench["result_valid"] is True
                and serving["exit_code"] in (0, 130) and plan["backend"] == backend
                and plan["config"] == config and e1b.valid_result(result, config["num_prompts"])
                and result.get("total_output_tokens") == config["num_prompts"] * config["output_len"])
    except (OSError, ValueError, KeyError, TypeError):
        return False


def successful(group, config, backend):
    return next((d for d in sorted(group.glob("attempt-*")) if complete(d, config, backend)), None)


def formal_complete():
    return all(successful(run_group(model, c, rep, backend),
                          config_for(c, model_key=model), backend)
               for model, c, rep, backend in MATRIX)


def run_group(model, concurrency, repetition, backend):
    return args.result_dir / "runs" / model / f"c{concurrency}" / f"rep{repetition}" / backend


def next_attempt(group):
    group.mkdir(parents=True, exist_ok=True)
    n = 1
    while True:
        directory = group / f"attempt-{n:04d}"
        try:
            directory.mkdir()
            return directory
        except FileExistsError:
            n += 1


def group_run(group, config, backend, require_graph):
    check_time()
    wait_port_free()
    directory = next_attempt(group)
    save(directory / "config.json", config)
    save(directory / "started.json", {"contract_id": CONTRACT_ID, "time": time.time(),
                                     "session": str(SESSION), "backend": backend})
    start = time.monotonic()
    serving = None
    status, reason, teardown = "FAILED", "", False
    try:
        serving = spawn(runner_args("serve", backend, directory / "config.json", directory, True),
                        directory / "serve_wrapper.log")
        until = time.monotonic() + args.ready_timeout
        while True:
            check_time()
            own_inner(serving, directory)
            if serving.poll() is not None:
                raise RuntimeError(f"serving exited before readiness: {serving.returncode}")
            try:
                plan, _ = e1b.build_plan(plan_args("bench", backend, directory))
                e1b.check_server(plan)
                break
            except (OSError, ValueError, KeyError):
                if time.monotonic() >= until:
                    raise TimeoutError("serving readiness/identity timeout; inspect logs")
                time.sleep(2)
        if require_graph and "Graph capturing finished" not in (directory / "serve.log").read_text(errors="replace"):
            raise RuntimeError("CUDA Graph capture evidence missing; no eager fallback allowed")
        client = spawn(runner_args("bench", backend, directory / "config.json", directory, True),
                       directory / "bench_wrapper.log")
        code = wait_child(client, args.client_timeout)
        if code != 0:
            raise RuntimeError(f"benchmark exit {code}")
        result = read_json(directory / "result.json")
        if (not e1b.valid_result(result, config["num_prompts"])
                or result.get("total_output_tokens") != config["num_prompts"] * config["output_len"]):
            raise RuntimeError("incomplete requests/output/metrics")
        status = "SUCCESS"
    except Interrupted as error:
        status, reason = "INTERRUPTED", str(error)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        reason = str(error)
    finally:
        # Client wrapper also relays termination to its owned command group.
        for child in list(CHILDREN.values()):
            if child is not serving:
                stop_child(child, emergency=STOP)
        if serving is not None:
            teardown = stop_child(serving, directory, emergency=STOP)
            try:
                wait_port_free()
            except OSError as error:
                teardown = False
                status = "FAILED"
                reason = "; ".join(filter(None, (reason, f"serving port not released: {error}")))
        if status == "SUCCESS" and (not teardown or not (directory / "serve_status.json").is_file()):
            status, reason = "FAILED", "serving teardown incomplete or forced"
        hashes = {rel: digest((directory / rel).read_bytes()) for rel in RUN_ARTIFACTS
                  if (directory / rel).is_file()}
        if status == "SUCCESS" and len(hashes) != len(RUN_ARTIFACTS):
            status, reason = "FAILED", "missing required run artifacts"
        save(directory / "status.json", {"status": status, "reason": reason,
             "elapsed_seconds": time.monotonic() - start, "contract_id": CONTRACT_ID,
             "teardown_graceful": teardown, "files": hashes})
    print(f"{status}: {directory} {reason}", flush=True)
    if status == "INTERRUPTED":
        raise Interrupted(reason)
    return directory, status == "SUCCESS"


def summary():
    global SUMMARY_NUMBER
    rows = []
    for model, c, rep, backend in MATRIX:
        group = run_group(model, c, rep, backend)
        good = successful(group, config_for(c, model_key=model), backend)
        attempts = sorted(group.glob("attempt-*"))
        latest = good or (attempts[-1] if attempts else None)
        record = {"status": "PENDING" if latest is None else "INCOMPLETE"}
        metrics = {}
        if latest:
            try:
                record = read_json(latest / "status.json")
                if not isinstance(record, dict):
                    raise ValueError("invalid status JSON type")
            except (OSError, ValueError, TypeError):
                record = {"status": "INCOMPLETE"}
            try:
                metrics = read_json(latest / "result.json")
                if not isinstance(metrics, dict):
                    raise ValueError("invalid result JSON type")
            except (OSError, ValueError, TypeError):
                metrics = {}
        state = "SUCCESS" if good else record.get("status", "INCOMPLETE")
        if not good and state == "SUCCESS":
            state = "INVALID_ARTIFACTS"
        rows.append({"model": MODEL_IDS[model], "model_key": model,
            "concurrency": c, "repetition": rep, "backend": backend,
            "status": state, "attempt": str(latest or ""), "reason": record.get("reason", ""),
            "wall_seconds": record.get("elapsed_seconds", ""),
            **{name: metrics.get(name, "") for name in METRICS if name != "wall_seconds"}})
    target = args.result_dir / "summaries" / f"{SESSION.name}-{SUMMARY_NUMBER:03d}.csv"
    SUMMARY_NUMBER += 1
    target.parent.mkdir(exist_ok=True)
    with target.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    means = []
    for model, points in CONCURRENCIES.items():
        for c in points:
            selected = [r for r in rows if r["model_key"] == model and r["concurrency"] == c]
            good = [r for r in selected if r["status"] == "SUCCESS"]
            row = {"model": MODEL_IDS[model], "model_key": model, "concurrency": c,
                   "backend": BACKENDS[0], "expected_runs": len(REPETITIONS),
                   "successful_runs": len(good), "missing_or_failed_runs": len(selected) - len(good),
                   "status": "COMPLETE" if len(good) == len(REPETITIONS) else "INCOMPLETE"}
            # Only validated successes enter arithmetic means/sample stddev.
            # P90 means are means of independent-run P90s, not pooled requests.
            for metric in METRICS:
                values = [r[metric] for r in good if type(r[metric]) in (int, float)]
                row[metric + "_mean"] = statistics.mean(values) if values else ""
                row[metric + "_stddev"] = statistics.stdev(values) if len(values) > 1 else ""
            means.append(row)
    mean_target = target.with_name(target.stem + "-mean.csv")
    with mean_target.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=means[0].keys())
        writer.writeheader()
        writer.writerows(means)
    print(f"Summary: {target}", flush=True)
    print(f"Means: {mean_target}", flush=True)
    return {"expected_runs": len(MATRIX), "successful_runs": sum(r["status"] == "SUCCESS" for r in rows),
            "details_csv": str(target), "means_csv": str(mean_target)}


def allocation_deadline():
    deadline = time.time() + args.time_limit_seconds
    if os.environ.get("SLURM_JOB_END_TIME", "").isdigit():
        return min(deadline, int(os.environ["SLURM_JOB_END_TIME"]))
    if os.environ.get("SLURM_JOB_ID"):
        # Read only the CURRENT job, never requests or changes resources.
        text = subprocess.check_output(["scontrol", "show", "job", os.environ["SLURM_JOB_ID"], "-o"],
                                       text=True, timeout=10)
        match = re.search(r"\bEndTime=([^ ]+)", text)
        if not match or match[1] in ("Unknown", "N/A"):
            raise RuntimeError("Cannot determine Slurm EndTime; refusing an unsafe time assumption")
        return min(deadline, dt.datetime.fromisoformat(match[1]).astimezone().timestamp())
    return deadline


def resolve_model(model):
    """Allow the historic HF ID without downloading or changing the runner."""
    local = Path(model).expanduser()
    if local.is_dir():
        return local.resolve()
    if model not in MODEL_IDS.values():
        raise ValueError(f"Model must be one of {tuple(MODEL_IDS.values())} or an existing local directory: {model}")
    from huggingface_hub import snapshot_download
    roots = [os.environ.get("ELASTICKV_MODEL_WEIGHT_CACHE"), LEGACY_MODEL_CACHE,
             os.environ.get("HF_HUB_CACHE"),
             Path(os.environ.get("HF_HOME", str(Path.home() / ".cache/huggingface"))) / "hub"]
    tried = []
    for root in dict.fromkeys(str(path) for path in roots if path):
        try:
            resolved = Path(snapshot_download(repo_id=model,
                        cache_dir=root, local_files_only=True)).resolve()
            if (resolved / "config.json").is_file():
                print(f"Offline model cache: {model} -> {resolved}", flush=True)
                return resolved
        except (OSError, ValueError):
            pass
        tried.append(root)
    raise ValueError(f"{model} not found in existing offline Hugging Face caches: "
                     + ", ".join(tried) + ". No network download was attempted.")


def check_model(model_key):
    model = args.models[model_key]
    config = read_json(model / "config.json")
    expected = {"model_type": "llama" if model_key == "llama" else "qwen3",
                "hidden_size": 4096, "num_hidden_layers": 32 if model_key == "llama" else 36,
                "num_attention_heads": 32, "num_key_value_heads": 8,
                "vocab_size": 128256 if model_key == "llama" else 151936}
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Expected local {MODEL_IDS[model_key]} model geometry/tokenizer vocabulary")
    index = model / "model.safetensors.index.json"
    files = {"config.json", "tokenizer.json", "tokenizer_config.json"}
    if index.is_file():
        files.add(index.name)
        files.update(read_json(index)["weight_map"].values())
    else:
        files.add("model.safetensors")
    metadata = {}
    for name in sorted(files):
        path = (model / name).resolve()
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing/empty local model file: {path}")
        stat = path.stat()
        metadata[name] = {"path": str(path), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        if name.endswith(".json"):
            metadata[name]["sha256"] = digest(path.read_bytes())
    # Shards are not read/hashed in full; their path/size/mtime are recorded.
    return metadata


def numerical_command():
    return [sys.executable, "-B", str(ROOT / "tools/run_static_fp8_triton.py"),
            "--allow-gpu-execution", "--", "--python-script",
            str(ROOT / "tools/validate_static_fp8_triton.py"), "--run-on-a100", "--device", "cuda:0"]


def validation_checkpoint(kind, toolchain, model_key="llama"):
    """Reuse only verified gates from a prior session of this exact contract."""
    if kind not in ("numerical", "eager", "graph"):
        raise ValueError(f"Unknown checkpoint: {kind}")
    for session in sorted((args.result_dir / "sessions").glob("*")):
        if session == SESSION:
            continue
        try:
            invocation = read_json(session / "invocation.json")
            if (invocation["contract_id"] != CONTRACT_ID
                    or invocation.get("jit_toolchain") != toolchain):
                continue
            if kind == "numerical":
                directory = session / "numerical"
                status = read_json(directory / "status.json")
                if (status["status"] != "SUCCESS" or status["exit_code"] != 0
                        or status["log_sha256"] != digest((directory / "validation.log").read_bytes())
                        or read_json(directory / "command.json") != numerical_command()):
                    continue
            else:
                directory = successful(session / "smoke" / model_key / kind,
                                       config_for(2, kind, model_key), "STATIC_FP8_TRITON")
                if directory is None:
                    continue
                if kind == "graph" and "Graph capturing finished" not in (directory / "serve.log").read_text(errors="replace"):
                    continue
            print(f"Reuse verified {kind} checkpoint: {directory}", flush=True)
            return directory
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return None


def numerical():
    directory = SESSION / "numerical"
    directory.mkdir()
    command = numerical_command()
    save(directory / "command.json", command)
    start = time.monotonic()
    process = spawn(command, directory / "validation.log")
    code = None
    try:
        code = wait_child(process, args.validation_timeout)
    finally:
        if process.pid in CHILDREN:
            stop_child(process, emergency=STOP)
        save(directory / "status.json", {"status": "SUCCESS" if code == 0 else "FAILED",
             "exit_code": code, "elapsed_seconds": time.monotonic() - start,
             "log_sha256": digest((directory / "validation.log").read_bytes())})
    if code:
        raise RuntimeError(f"Numerical validation failed ({code}); no serving will be launched")
    return directory


GPU_PREFLIGHT = r'''
import json,os,shutil
import torch
assert torch.cuda.device_count()==1, "Expected exactly one visible allocated GPU"
torch.cuda.set_device(0)
p=torch.cuda.get_device_properties(0)
free,total=torch.cuda.mem_get_info(0)
assert "A100" in p.name and torch.cuda.get_device_capability(0)==(8,0), "Requires A100/SM80"
assert total>=75*2**30, "Requires A100 80GB, not a 40GB/MIG slice"
assert free>=48*2**30, "Need >=48 GiB initially free for weights+20GiB KV+workspace; not an OOM guarantee"
ninja=shutil.which("ninja")
nvcc=shutil.which("nvcc") or os.path.join(os.environ.get("CUDA_HOME",""),"bin/nvcc")
nvcc=nvcc if os.path.isfile(nvcc) else None
assert ninja and nvcc, "Missing JIT tools; run launcher --check before submitting"
print(json.dumps({"gpu":p.name,"sm":[8,0],"total_bytes":total,"free_bytes":free,
 "uuid":str(getattr(p,"uuid","unavailable")),"torch":torch.__version__,
 "ninja":ninja,"nvcc":nvcc,
 "CUDA_VISIBLE_DEVICES":os.environ.get("CUDA_VISIBLE_DEVICES")},indent=2))
'''


def run():
    global SESSION, DEADLINE, CONTRACT_ID
    if ROOT != EXPECTED_ROOT or git("rev-parse", "--show-toplevel") != str(ROOT) or git("branch", "--show-current") != "vllm-baseline":
        raise ValueError("Must use the specified vllm-baseline worktree")
    for worktree in re.findall(r"^worktree (.+)$", git("worktree", "list", "--porcelain"), re.M):
        if args.result_dir.is_relative_to(Path(worktree).resolve()):
            raise ValueError("Result directory must be outside all project worktrees")
    # Also check the existing offline model cache on the login node during
    # --dry-run, so a missing checkpoint does not waste a scarce GPU allocation.
    args.models = {"llama": resolve_model(args.llama_model), "qwen": resolve_model(args.qwen_model)}
    model_metadata = {model: check_model(model) for model in MODEL_IDS}
    # CPU metadata only; device calls and port probes occur below execute gate.
    binding = launch.inspect_binding(WHEEL)
    toolchain = launch.inspect_toolchain(launch.runtime_environment(WHEEL))
    print(json.dumps({"mode": args.mode, "dry_run": not args.execute,
        "models": {m: str(path) for m, path in args.models.items()},
        "results": str(args.result_dir), "binding": binding,
        "jit_toolchain": toolchain,
        "concurrencies": CONCURRENCIES, "backends": BACKENDS, "repetitions": REPETITIONS,
        "formal_runs": len(MATRIX),
        "run_admission_seconds": args.run_budget_seconds,
        "reserve_seconds": args.reserve_seconds,
        "formal_configs": {m: config_for(points[-1], model_key=m) for m, points in CONCURRENCIES.items()}}, indent=2), flush=True)
    if not args.execute:
        print("DRY RUN: verified offline model files; no GPU imports/probes, port/network probes, output writes, serving or benchmark.")
        print("Gates: GPU/models -> native numerical tool (FlashInfer reference retained) -> eager/Graph smoke per model -> 42-run Triton matrix.")
        for model, c, rep, backend in MATRIX:
            config = config_for(c, model_key=model)
            print(f"planned {model}/c{c}/rep{rep}/{backend}: fresh server; config={json.dumps(config, sort_keys=True)}")
            # Build the exact existing runner's commands without writing a
            # temporary config or contacting any device/server.
            for stage in ("serve", "bench"):
                with_config = SimpleNamespace(stage=stage, backend=backend,
                    config=args.result_dir / "dry-run-config.json", run_dir=run_group(model, c, rep, backend),
                    wheel_package=WHEEL, allow_gpu_execution=False)
                plan, _ = e1b.build_plan(with_config, config=config)
                print(f"  {stage}: {plan['shell_command']}")
        return 0
    # --execute is the user's explicit opt-in. A Slurm allocation is typical
    # (both sinteractive and sbatch), but its environment variables are not
    # required: the actual A100/SM80/VRAM preflight remains mandatory.
    DEADLINE = allocation_deadline()
    check_time()
    wait_port_free()
    versions = {name: importlib.metadata.version(name) for name in
                ("torch", "triton", "flashinfer-python", "transformers", "tokenizers", "safetensors", "aiohttp")}
    # Only semantic sources belong in the resume contract. Changing the
    # Slurm wrapper/controller must not invalidate otherwise comparable runs.
    source = {rel: digest((ROOT / rel).read_bytes()) for rel in
              (*e1b.SOURCE_FILES, "tools/validate_static_fp8_triton.py")}
    # JSON decodes arrays as lists, so contract values must already be lists;
    # otherwise resuming the SAME experiment falsely reports a mismatch.
    contract = {"experiment": "static-fp8-v1-fig4-42",
                "configs": {m: config_for(points[-1], model_key=m) for m, points in CONCURRENCIES.items()},
                "concurrencies": {m: list(points) for m, points in CONCURRENCIES.items()},
                "repetitions": list(REPETITIONS), "backends": list(BACKENDS),
                "versions": versions, "source_sha256": source, "model_files": model_metadata,
                "source_head": binding["git_head"], "timing": "0", "layout": "NHD"}
    CONTRACT_ID = digest(json.dumps(contract, sort_keys=True).encode())
    args.result_dir.mkdir(parents=True, exist_ok=True)
    with (args.result_dir / ".sweep.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        contract_file = args.result_dir / "contract.json"
        if contract_file.exists():
            if read_json(contract_file) != contract:
                raise ValueError("Resume contract differs (source/model/config/version); use a new result directory")
        else:
            save(contract_file, contract)
        stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        allocation_id = os.environ.get("SLURM_JOB_ID", "interactive")
        SESSION = args.result_dir / "sessions" / f"{stamp}_job{allocation_id}"
        SESSION.mkdir(parents=True)
        save(SESSION / "invocation.json", {"arguments": vars(args) | {"models": {m: str(p) for m, p in args.models.items()},
             "result_dir": str(args.result_dir)}, "deadline_epoch": DEADLINE, "contract_id": CONTRACT_ID,
             "git_status": git("status", "--porcelain=v1"), "binding": binding,
             "jit_toolchain": toolchain,
             "supervisor_sha256": digest((ROOT / "tools/run_static_fp8_e1b_sweep.sh").read_bytes()),
             "slurm_wrapper_sha256": digest((ROOT / "tools/static_fp8_e1b.sbatch").read_bytes()),
             "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES")})
        (SESSION / "source.diff").write_text(git("diff", "--binary", "HEAD") + "\n")
        # /dev/stdin is used only INSIDE the authorized allocated process.
        command = [sys.executable, "-B", str(ROOT / "tools/run_static_fp8_triton.py"),
                   "--allow-gpu-execution", "--", "--python-script", "/dev/stdin"]
        with (SESSION / "gpu_preflight.log").open("x") as log:
            subprocess.run(command, input=GPU_PREFLIGHT, text=True, stdout=log,
                           stderr=subprocess.STDOUT, check=True, timeout=120)
        outcome = "FAILED"
        try:
            if args.mode != "sweep-only":
                numeric = validation_checkpoint("numerical", toolchain) or numerical()
                gates = {}
                for model in MODEL_IDS:
                    gates[model] = []
                    for mode in ("eager", "graph"):
                        directory = validation_checkpoint(mode, toolchain, model)
                        if directory is not None:
                            good = True
                        else:
                            directory, good = group_run(SESSION / "smoke" / model / mode,
                                config_for(2, mode, model), "STATIC_FP8_TRITON", mode == "graph")
                        if not good:
                            raise RuntimeError(f"{model} {mode} smoke failed; formal benchmark stopped")
                        gates[model].append(str(directory))
                save(SESSION / "gates_passed.json", {"contract_id": CONTRACT_ID,
                     "numerical": str(numeric), "smoke": gates})
            else:
                matched = False
                for marker in (args.result_dir / "sessions").glob("*/gates_passed.json"):
                    try:
                        record = read_json(marker)
                        numeric = Path(record["numerical"])
                        ok_numeric = read_json(numeric / "status.json")
                        valid = (ok_numeric["status"] == "SUCCESS" and
                                 ok_numeric["log_sha256"] == digest((numeric / "validation.log").read_bytes()))
                        matched = (record["contract_id"] == CONTRACT_ID and valid and all(
                            complete(Path(d), config_for(2, mode, model), "STATIC_FP8_TRITON")
                            for model in MODEL_IDS
                            for d, mode in zip(record["smoke"][model], ("eager", "graph"), strict=True)))
                    except (OSError, ValueError, KeyError):
                        matched = False
                    if matched:
                        break
                if not matched:
                    raise ValueError("sweep-only requires complete numerical/eager/Graph gates for this contract")
            if args.mode != "validate-only":
                for model, c, rep, backend in MATRIX:
                    group = run_group(model, c, rep, backend)
                    config = config_for(c, model_key=model)
                    if successful(group, config, backend):
                        continue
                    check_time()
                    if time.time() + args.run_budget_seconds >= DEADLINE - args.reserve_seconds:
                        raise Interrupted("insufficient time for the next backend run")
                    directory, good = group_run(group, config, backend, True)
                    summary()
                    if not good:
                        raise RuntimeError("formal run failed; stop allocation and inspect logs before retry")
                if not formal_complete():
                    raise RuntimeError("all 42 STATIC_FP8_TRITON formal runs must have complete SUCCESS artifacts")
            outcome = "VALIDATED" if args.mode == "validate-only" else "COMPLETE"
            return 0
        except Interrupted as error:
            outcome = "DEFERRED"
            print(f"Resume later: {error}", flush=True)
            return 0
        finally:
            for process in list(CHILDREN.values()):
                stop_child(process, emergency=True)
            report = summary()
            save(SESSION / "session_status.json", {"status": outcome, "time": time.time(), **report})


def self_test():
    # Pure CPU fixture: exercise success revalidation, failed/incomplete resume,
    # non-overwrite attempt numbering. No vLLM child or model is started.
    global CONTRACT_ID
    CONTRACT_ID = "self-test"
    assert REPETITIONS == (1, 2, 3)
    assert BACKENDS == ("STATIC_FP8_TRITON",)
    assert len(MATRIX) == len(set(MATRIX)) == 42
    assert all(sum(m == model for m, _, _, _ in MATRIX) == 21 for model in MODEL_IDS)
    contract_shape = {"concurrencies": {m: list(points) for m, points in CONCURRENCIES.items()},
                      "repetitions": list(REPETITIONS), "backends": list(BACKENDS)}
    assert json.loads(json.dumps(contract_shape)) == contract_shape
    with tempfile.TemporaryDirectory(prefix="static-fp8-resume-") as tmp:
        def fixture(group, concurrency, model="llama", value=1):
            d = next_attempt(group)
            cfg = config_for(concurrency, model_key=model)
            save(d / "config.json", cfg)
            save(d / "bench_status.json", {"exit_code": 0, "result_valid": True})
            save(d / "serve_status.json", {"exit_code": 130})
            save(d / "serve.json", {"backend": "STATIC_FP8_TRITON", "config": cfg})
            (d / "serve.log").write_text("CPU fixture: serving log\n")
            (d / "bench.log").write_text("CPU fixture: benchmark log\n")
            save(d / "bench.json", {"backend": "STATIC_FP8_TRITON", "config": cfg})
            result = {name: value for name in ("duration", "output_throughput", "mean_ttft_ms", "p90_ttft_ms",
                      "mean_tpot_ms", "p90_tpot_ms", "native_preempt_count")}
            result.update(completed=600, failed=0, total_output_tokens=600*1024)
            save(d / "result.json", result)
            hashes = {p.name: digest(p.read_bytes()) for p in d.iterdir()}
            save(d / "status.json", {"status": "SUCCESS", "elapsed_seconds": value,
                 "contract_id": CONTRACT_ID, "files": hashes})
            return d

        group = Path(tmp) / "run"
        d = fixture(group, 28)
        cfg = config_for(28)
        assert complete(d, cfg, "STATIC_FP8_TRITON")
        assert successful(group, cfg, "STATIC_FP8_TRITON") == d
        assert not complete(d, cfg, "FLASHINFER")
        d2 = next_attempt(group)
        assert d2 != d and not complete(d2, cfg, "STATIC_FP8_TRITON")
        save(d2 / "status.json", {"status": "FAILED", "contract_id": CONTRACT_ID})
        assert not complete(d2, cfg, "STATIC_FP8_TRITON")
        # Corrupt only our temporary fixture: SUCCESS must not hide bad data.
        (d / "result.json").write_text("{}")
        assert not complete(d, cfg, "STATIC_FP8_TRITON")
        # Exercise the actual 42-run completion check and 14 mean/stddev rows.
        global SESSION
        args.result_dir = Path(tmp)
        SESSION = Path(tmp) / "sessions/cpu-self-test"
        assert not formal_complete()
        for model, c, rep, backend in MATRIX:
            last = fixture(run_group(model, c, rep, backend), c, model, value=rep)
        assert formal_complete()
        report = summary()
        rows = list(csv.DictReader(Path(report["details_csv"]).open()))
        means = list(csv.DictReader(Path(report["means_csv"]).open()))
        assert report["expected_runs"] == report["successful_runs"] == 42
        assert len(rows) == 42 and all(r["status"] == "SUCCESS" and r["backend"] == BACKENDS[0] for r in rows)
        assert len(means) == 14 and all(r["status"] == "COMPLETE" and r["successful_runs"] == "3" for r in means)
        assert all(float(r["output_throughput_mean"]) == 2 and float(r["output_throughput_stddev"]) == 1 for r in means)
        (last / "result.json").write_text("{}")
        assert not formal_complete()
        report = summary()
        means = list(csv.DictReader(Path(report["means_csv"]).open()))
        assert report["successful_runs"] == 41
        assert means[-1]["status"] == "INCOMPLETE" and means[-1]["successful_runs"] == "2"
    print("CPU self-test passed: resume/corruption checks; exactly 42 successes and 14 three-repeat groups")


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--llama-model", default=MODEL_IDS["llama"], help="Llama HF ID or existing local directory")
parser.add_argument("--qwen-model", default=MODEL_IDS["qwen"], help="Qwen HF ID or existing local directory")
parser.add_argument("--result-dir", type=Path)
parser.add_argument("--mode", choices=("full", "validate-only", "sweep-only"), default="full")
parser.add_argument("--port", type=int, default=8000)
parser.add_argument("--time-limit-seconds", type=int, default=14400,
                    help="Additional local upper bound; actual Slurm EndTime takes precedence")
parser.add_argument("--reserve-seconds", type=int, default=300)
parser.add_argument("--run-budget-seconds", type=int, default=1200,
                    help="Admission estimate per run, not a performance promise or hard timeout")
parser.add_argument("--ready-timeout", type=int, default=900)
parser.add_argument("--client-timeout", type=int, default=7200)
parser.add_argument("--validation-timeout", type=int, default=3600)
parser.add_argument("--self-test", action="store_true")
mode = parser.add_mutually_exclusive_group()
mode.add_argument("--dry-run", action="store_true")
mode.add_argument("--execute", action="store_true")
args = parser.parse_args()
try:
    if args.self_test:
        args.models = {m: Path("/cpu-self-test") / m for m in MODEL_IDS}
        self_test()
        sys.exit(0)
    if args.result_dir is None:
        parser.error("--result-dir is required")
    args.result_dir = args.result_dir.expanduser().resolve()
    if not 1 <= args.port <= 65535 or any(getattr(args, field) <= 0 for field in
            ("time_limit_seconds", "reserve_seconds", "run_budget_seconds", "ready_timeout", "client_timeout", "validation_timeout")):
        parser.error("port/time limits must be positive and valid")
    # Only this process and future children, never the user's persistent shell.
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      VLLM_BENCHMARK_CUDA_TIMING="0", VLLM_KV_CACHE_LAYOUT="NHD")
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGUSR1):
        signal.signal(sig, signal_stop)
    sys.exit(run())
except (OSError, ValueError, RuntimeError, KeyError, subprocess.SubprocessError) as error:
    print(f"ERROR: {error}", file=sys.stderr, flush=True)
    for process in list(CHILDREN.values()):
        stop_child(process, emergency=True)
    sys.exit(2)
PY
