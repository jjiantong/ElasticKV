"""Bind this worktree's Python to the original 0.15.0 wheel in every worker.

Only activated by run_static_fp8_triton.py. Unlike a parent-only sys.path fix,
this hook also runs in spawned engine/worker processes. It does not load the
native extension or probe a GPU; actual engine execution does that later.
"""

import importlib.abc
import importlib.machinery
import importlib.metadata
import importlib.util
import os
import sys
from pathlib import Path


def validate_versions(root, wheel, source_version):
    """Check the installed release independently of the local SCM marker.

    This checkout's ignored _version.py was generated from its research Git
    history. The observed marker is audited, not an alternative vLLM release.
    Keep it unchanged, and require the native-call wrapper to match the wheel.
    Unknown markers/interfaces must be reviewed rather than silently accepted.
    """
    distributions = [
        importlib.metadata.PathDistribution(path)
        for path in wheel.parent.glob("vllm-*.dist-info")
    ]
    if (
        len(distributions) != 1
        or distributions[0].metadata["Name"].lower() != "vllm"
        or distributions[0].version != "0.15.0"
    ):
        raise RuntimeError("Native package must belong to one vLLM 0.15.0 wheel")
    if source_version not in ("0.15.0", "0.1.dev12+gaf124bcd3"):
        raise RuntimeError(f"Unreviewed vLLM source version: {source_version}")
    relative = "vllm/_custom_ops.py"
    if (root / relative).read_bytes() != (wheel / "_custom_ops.py").read_bytes():
        raise RuntimeError("Worktree native-call wrapper differs from the 0.15.0 wheel")
    return distributions[0].version


class GeneratedWheelSources(importlib.abc.MetaPathFinder):
    """Use wheel copies of missing generated sources, never main's checkout."""

    def __init__(self, wheel):
        self.wheel = wheel

    def find_spec(self, fullname, path=None, target=None):
        if not fullname.startswith(("vllm.third_party.", "vllm.grpc.")):
            return None
        directory = self.wheel.joinpath(*fullname.split(".")[1:-1])
        return importlib.machinery.PathFinder.find_spec(fullname, [str(directory)])


def configure():
    root = Path(os.environ["STATIC_FP8_TRITON_SOURCE_ROOT"]).resolve()
    wheel = Path(os.environ["STATIC_FP8_TRITON_WHEEL_PACKAGE"]).resolve()
    # Put the worktree before CWD, including when launched from main's CWD.
    sys.path.insert(0, str(root))
    # Set package paths BEFORE __init__. Prefer the local generated SCM marker
    # when present; otherwise the wheel supplies the missing generated file.
    # Do not rewrite either version or replace worktree Python with wheel code.
    if "vllm" not in sys.modules:
        package_spec = importlib.machinery.PathFinder.find_spec("vllm", [str(root)])
        if package_spec is None or package_spec.loader is None:
            raise RuntimeError("Missing worktree vLLM package")
        package_spec.submodule_search_locations[:] = [str(root / "vllm"), str(wheel)]
        package = importlib.util.module_from_spec(package_spec)
        sys.modules["vllm"] = package
        package_spec.loader.exec_module(package)
    vllm = sys.modules["vllm"]
    if Path(vllm.__file__).resolve() != root / "vllm/__init__.py":
        raise RuntimeError(f"Wrong vLLM Python source: {vllm.__file__}")
    wheel_version = validate_versions(root, wheel, vllm.__version__)
    generated_version = root / "vllm/_version.py"
    if not generated_version.is_file():
        generated_version = wheel / "_version.py"
    version_module = sys.modules.get("vllm._version")
    if (
        version_module is None
        or Path(version_module.__file__).resolve() != generated_version.resolve()
    ):
        raise RuntimeError("Wrong vLLM generated version module")
    vllm.__path__[:] = [str(root / "vllm"), str(wheel)]
    # Registered after PathFinder: checked-in worktree source always wins.
    # Baseline omits some generated third-party/protobuf modules from Git.
    sys.meta_path.append(GeneratedWheelSources(wheel))
    spec = importlib.util.find_spec("vllm._C")
    if spec is None or Path(spec.origin).resolve() != wheel / "_C.abi3.so":
        raise RuntimeError(f"Wrong vLLM native extension: {spec}")
    for relative in (
        "v1/attention/backends/static_fp8_triton.py",
        "v1/attention/ops/static_fp8.py",
        "v1/attention/ops/triton_unified_attention.py",
    ):
        source = root / "vllm" / relative
        name = "vllm." + relative[:-3].replace("/", ".")
        module_spec = importlib.machinery.PathFinder.find_spec(
            name, [str(source.parent)]
        )
        if module_spec is None or Path(module_spec.origin).resolve() != source:
            raise RuntimeError(f"Wrong backend/kernel source: {name}")
    print(
        f"[StaticFP8Runtime] pid={os.getpid()} version={vllm.__version__} "
        f"wheel_version={wheel_version} version_source={version_module.__file__} "
        f"source={vllm.__file__} "
        f"native={spec.origin} timing={os.environ.get('VLLM_BENCHMARK_CUDA_TIMING')}",
        file=sys.stderr,
        flush=True,
    )


if os.environ.get("STATIC_FP8_TRITON_RUNTIME") == "1":
    try:
        configure()
    except Exception as error:
        # Python otherwise prints-and-ignores sitecustomize exceptions.
        sys.stderr.write(f"[StaticFP8Runtime][FATAL] {error}\n")
        sys.stderr.flush()
        os._exit(78)
