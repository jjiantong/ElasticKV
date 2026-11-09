#!/usr/bin/env python3
"""Check a source/wheel binding without GPU access, or explicitly launch vLLM.

--check runs the actual runtime hook/package initializer in a CPU-only child,
with CUDA/NVML/device APIs forbidden and vLLM native extensions never loaded.
A launch requires --allow-gpu-execution. --dry-run stays metadata-only.
"""

import argparse
import importlib.machinery
import importlib.metadata
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def inspect_toolchain(environment):
    """CPU-only FlashInfer JIT prerequisites; --version commands never compile.

    Match flashinfer.jit.cpp_ext.get_cuda_path's CUDA_HOME/CUDA_PATH/nvcc
    precedence. A torch CUDA wheel supplies runtime libraries, not nvcc.
    """
    env = environment
    home = env.get("CUDA_HOME") or env.get("CUDA_PATH")
    if not home:
        nvcc_on_path = shutil.which("nvcc", path=env.get("PATH", ""))
        home = (
            str(Path(nvcc_on_path).parent.parent) if nvcc_on_path else "/usr/local/cuda"
        )
    home = Path(home).resolve()
    if not home.is_dir():
        raise ValueError(
            f"Missing CUDA toolkit: {home}; set CUDA_HOME before submitting"
        )
    nvcc = env.get("FLASHINFER_NVCC", str(home / "bin/nvcc"))
    nvcc = nvcc.replace("${cuda_home}", str(home)).replace("$cuda_home", str(home))
    nvcc = shutil.which(nvcc, path=env.get("PATH", ""))
    if not nvcc:
        raise ValueError(f"Missing executable nvcc in CUDA toolkit {home}")
    for relative in (
        "include/cuda.h",
        "include/cuda_runtime.h",
        "lib64/libcudart.so",
        "lib64/stubs/libcuda.so",
    ):
        if not (home / relative).is_file():
            raise ValueError(f"Incomplete CUDA toolkit: {home / relative}")
    ninja = shutil.which("ninja", path=env.get("PATH", ""))
    cxx = shlex.split(env.get("CXX", "c++"))
    if not ninja or not cxx or not shutil.which(cxx[0], path=env.get("PATH", "")):
        raise ValueError(
            "FlashInfer JIT requires executable ninja and CXX (default c++)"
        )

    def version(command):
        return subprocess.check_output(
            [*command, "--version"],
            env=env,
            text=True,
            stderr=subprocess.STDOUT,
            timeout=15,
        ).strip()

    nvcc_version = version([nvcc])
    match = re.search(r"release (\d+)\.(\d+),", nvcc_version)
    if not match:
        raise ValueError(f"Cannot parse nvcc --version: {nvcc_version}")
    cuda_version = f"{match[1]}.{match[2]}"
    torch_version = importlib.metadata.version("torch")
    tag = re.search(r"\+cu(\d+)", torch_version)
    torch_cuda = f"{tag[1][:-1]}.{tag[1][-1]}" if tag else None
    if torch_cuda and int(match[1]) != int(tag[1][:-1]):
        raise ValueError(
            f"CUDA toolkit {cuda_version} major differs from torch {torch_version}"
        )
    return {
        "cuda_home": str(home),
        "nvcc": nvcc,
        "cuda_version": cuda_version,
        "torch_cuda_build": torch_cuda,
        "minor_version_mismatch": torch_cuda is not None and cuda_version != torch_cuda,
        "ninja": ninja,
        "ninja_version": version([ninja]),
        "cxx": cxx,
        "cxx_version": version(cxx).splitlines()[0],
        "note": "Prerequisites only; no compilation, native load or GPU access. "
        "A CUDA minor mismatch still requires real JIT/load validation.",
    }


def inspect_binding(wheel_package):
    wheel = Path(wheel_package).resolve()
    if not (wheel / "_C.abi3.so").is_file():
        raise ValueError(f"Missing native wheel extension: {wheel / '_C.abi3.so'}")
    distributions = [
        importlib.metadata.PathDistribution(path)
        for path in wheel.parent.glob("vllm-*.dist-info")
    ]
    if len(distributions) != 1 or distributions[0].version != "0.15.0":
        raise ValueError(
            "The native package must belong to exactly one vLLM 0.15.0 wheel"
        )
    versions = {name: importlib.metadata.version(name) for name in ("torch", "triton")}
    if versions["torch"].split("+")[0] != "2.9.1" or versions["triton"] != "3.5.1":
        raise ValueError(
            f"Expected the existing torch 2.9.1 / Triton 3.5.1 stack: {versions}"
        )
    modules = {}
    for name in (
        "vllm",
        "vllm.v1.attention.backends.registry",
        "vllm.v1.attention.backends.static_fp8_triton",
        "vllm.v1.attention.ops.static_fp8",
        "vllm.v1.attention.ops.triton_unified_attention",
    ):
        parts = name.split(".")
        directory = ROOT.joinpath(*parts[:-1])
        spec = importlib.machinery.PathFinder.find_spec(name, [str(directory)])
        if spec is None or spec.origin is None:
            raise ValueError(f"Missing source module: {name}")
        origin = Path(spec.origin).resolve()
        if not origin.is_relative_to(ROOT):
            raise ValueError(f"Module resolves outside the worktree: {name}={origin}")
        modules[name] = str(origin)
    return {
        "source_root": str(ROOT),
        "source_modules": modules,
        "native_extension": str(wheel / "_C.abi3.so"),
        "vllm_wheel_version": distributions[0].version,
        **versions,
        "git_head": subprocess.check_output(
            ["git", "--no-optional-locks", "-C", str(ROOT), "rev-parse", "HEAD"],
            text=True,
        ).strip(),
        "gpu_access": False,
        "launch_kv_cache_layout": "NHD",
        "launch_benchmark_cuda_timing": "0",
        "note": (
            "Paths/metadata checked only; native ABI, imports and GPU execution "
            "are not validated."
        ),
    }


def check_runtime_binding(wheel_package):
    """Exercise the SAME fatal hook as workers, installing guards before import.

    -S defers sitecustomize until guards exist; no vLLM modules are mocked.
    This validates Python startup/version/path binding, NOT native ABI or GPU
    execution. The installed torch is imported on CPU before its device APIs
    are denied. NVML functions are denied even before that torch import.
    """
    script = r"""
import importlib.abc, importlib.machinery, importlib.util, json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(os.environ["STATIC_FP8_TRITON_WHEEL_PACKAGE"]).parent))

class DeviceAccessForbidden(BaseException):
    pass

def deny(name):
    # Distinct identities are required by torch._dynamo's function rule tables.
    def blocked(*args, **kwargs):
        raise DeviceAccessForbidden("Device API forbidden in --check: " + name)
    return blocked

class NoNativeLoad(importlib.abc.Loader):
    def create_module(self, spec):
        raise DeviceAccessForbidden("Native module load forbidden: " + spec.name)
    def exec_module(self, module):
        raise DeviceAccessForbidden("Native module load forbidden: " + module.__name__)

import pynvml
assert pynvml.nvmlLib is None, "NVML was unexpectedly initialized"
for name in dir(pynvml):
    value = getattr(pynvml, name)
    if (
        name.startswith("nvml")
        or name in ("_LoadNvmlLibrary", "_nvmlGetFunctionPointer")
    ) and callable(value) and not isinstance(value, type):
        setattr(pynvml, name, deny(name))

class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in ("amdsmi", "cuda", "cupy") or fullname.startswith(
            ("vllm.platforms", "vllm.third_party.pynvml")
        ):
            raise DeviceAccessForbidden("Device module forbidden: " + fullname)
        if fullname.startswith("vllm."):
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
            if spec and isinstance(
                spec.loader, importlib.machinery.ExtensionFileLoader
            ):
                # Resolving the native path is required by the real hook.
                # Block loader execution, including its PyInit/create_module.
                spec.loader = NoNativeLoad()
                return spec
        return None

sys.meta_path.insert(0, Guard())
import torch
for name in (
    "_lazy_init", "is_available", "device_count", "get_device_capability",
    "get_device_properties", "current_device", "set_device", "synchronize", "init",
):
    setattr(torch.cuda, name, deny(name))
for name in dir(torch._C):
    if name.startswith(("_cuda_", "_accelerator_")) and callable(
        getattr(torch._C, name)
    ):
        setattr(torch._C, name, deny(name))

# This is the real sitecustomize entry point, including its exit-78 handler.
import sitecustomize
import vllm
from vllm.v1.attention.backends.registry import AttentionBackendEnum
backend = AttentionBackendEnum["STATIC_FP8_TRITON"].get_path()
assert backend == "vllm.v1.attention.backends.static_fp8_triton.StaticFP8TritonBackend"
assert not torch.cuda._initialized
assert pynvml.nvmlLib is None
assert "vllm._C" not in sys.modules
root = Path(os.environ["STATIC_FP8_TRITON_SOURCE_ROOT"]).resolve()
assert Path(sitecustomize.__file__).resolve() == (
    root / "tools/static_fp8_runtime/sitecustomize.py"
)
print(json.dumps({
    "runtime_hook": sitecustomize.__file__, "source_module": vllm.__file__,
    "source_version": vllm.__version__,
    "version_module": sys.modules["vllm.version"].__file__,
    "generated_version_module": sys.modules["vllm._version"].__file__,
    "native_extension": importlib.util.find_spec("vllm._C").origin,
    "registry_module": sys.modules[AttentionBackendEnum.__module__].__file__,
    "backend": backend, "cuda_initialized": False, "nvml_initialized": False,
    "native_extension_loaded": False, "device_apis_guarded": True,
}))
"""
    result = subprocess.run(
        [sys.executable, "-B", "-S", "-c", script],
        env=runtime_environment(Path(wheel_package)),
        cwd=Path(wheel_package).resolve().parent,
        capture_output=True,
        text=True,
        timeout=90,
    )
    if result.returncode:
        raise ValueError(
            f"CPU runtime binding check failed (exit {result.returncode}):\n"
            f"{result.stderr}"
        )
    report = json.loads(result.stdout)
    report["exit_code"] = result.returncode
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--wheel-package",
        type=Path,
        default=Path(sys.prefix)
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages/vllm",
    )
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the exact launch command without imports or execution",
    )
    parser.add_argument("--allow-gpu-execution", action="store_true")
    parser.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="Arguments after -- go to the vLLM CLI; or use --python-script FILE ...",
    )
    args = parser.parse_args()
    report = inspect_binding(args.wheel_package)
    if args.check:
        report["jit_toolchain"] = inspect_toolchain(
            runtime_environment(args.wheel_package)
        )
        report["runtime_binding"] = check_runtime_binding(args.wheel_package)
        report["note"] = (
            "Actual runtime hook, version checks and package/registry imports "
            "passed with device access forbidden; native extension resolved "
            "but not loaded. Native ABI and GPU execution remain unvalidated."
        )
        print(json.dumps(report, indent=2))
        return
    if not args.allow_gpu_execution and not args.dry_run:
        parser.error(
            "Only --check is CPU-only. Launching requires --allow-gpu-execution."
        )
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("Provide a vLLM command after --")
    environment = runtime_environment(args.wheel_package)
    if not args.dry_run:
        report["jit_toolchain"] = inspect_toolchain(environment)
    if command[0] == "--python-script":
        if len(command) < 2:
            parser.error("--python-script requires a script path")
        invocation = [sys.executable, "-B", *command[1:]]
    else:
        invocation = [sys.executable, "-B", "-m", "vllm.entrypoints.cli.main", *command]
    report["command"] = shlex.join(invocation)
    report["dry_run"] = args.dry_run
    print(json.dumps(report, indent=2), flush=True)
    if not args.dry_run:
        os.execve(sys.executable, invocation, environment)


def runtime_environment(wheel_package):
    """One environment policy for both backends; changes only future children."""
    environment = os.environ.copy()
    for name in list(environment):
        if (
            name.startswith(("ELASTICKV_", "BACKUP_STORE_", "BACKUP_RESTORE_"))
            or name == "BASE_EXEC_DEBUG"
        ):
            environment.pop(name)
    binary_directory = str(Path(sys.executable).parent)
    search_path = [binary_directory] + [
        part
        for part in environment.get("PATH", "").split(os.pathsep)
        if part and part != binary_directory
    ]
    environment.update(
        {
            "PATH": os.pathsep.join(search_path),
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": os.pathsep.join(
                [str(ROOT / "tools/static_fp8_runtime"), str(ROOT)]
            ),
            "STATIC_FP8_TRITON_RUNTIME": "1",
            "STATIC_FP8_TRITON_SOURCE_ROOT": str(ROOT),
            "STATIC_FP8_TRITON_WHEEL_PACKAGE": str(wheel_package.resolve()),
            "VLLM_BENCHMARK_CUDA_TIMING": "0",
            "VLLM_KV_CACHE_LAYOUT": "NHD",
        }
    )
    return environment


if __name__ == "__main__":
    main()
