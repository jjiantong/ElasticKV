#!/usr/bin/env python3
"""Check a source/wheel binding without GPU access, or explicitly launch vLLM.

--check uses only the standard library. It never imports torch, vLLM,
FlashInfer, Triton or a native extension. A launch requires --allow-gpu-execution.
"""

import argparse
import importlib.machinery
import importlib.metadata
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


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
