"""CPU-only entry-point checks. No vLLM engine, driver or network is started."""

import ast
import contextlib
import functools
import importlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
runner = importlib.import_module("run_static_fp8_e1b")
launcher = importlib.import_module("run_static_fp8_triton")


class EntryPointTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.config = self.directory / "experiment.json"
        self.config.write_text(json.dumps({"model": "local model with spaces"}))
        self.args = SimpleNamespace(
            config=self.config,
            run_dir=self.directory / "run",
            backend="STATIC_FP8_TRITON",
            stage="serve",
            allow_gpu_execution=False,
            wheel_package=self.directory / "wheel/vllm",
        )
        preflight = patch.object(
            runner, "inspect_binding", return_value={"source_root": str(ROOT)}
        )
        preflight.start()
        self.addCleanup(preflight.stop)

    def test_backend_pair_has_identical_conditions_and_argv(self):
        custom, _ = runner.build_plan(self.args)
        self.args.backend = "FLASHINFER"
        native, _ = runner.build_plan(self.args)
        self.assertEqual(custom["comparison_id"], native["comparison_id"])
        self.assertEqual(custom["environment"], native["environment"])
        custom_argv = custom["argv"].copy()
        custom_argv[custom_argv.index("--attention-backend") + 1] = "FLASHINFER"
        self.assertEqual(custom_argv, native["argv"])
        self.assertEqual(custom["config"]["input_len"], 4096)
        self.assertEqual(custom["config"]["output_len"], 1024)
        self.assertEqual(custom["config"]["num_prompts"], 600)
        self.assertEqual(custom["environment"]["VLLM_BENCHMARK_CUDA_TIMING"], "0")

    def test_bench_reuses_vllm_client_and_metric_flags(self):
        self.args.stage = "bench"
        plan, _ = runner.build_plan(self.args)
        command = plan["argv"]
        self.assertIn("openai-chat", command)
        self.assertIn("ttft,tpot", command)
        self.assertIn("--ignore-eos", command)
        self.assertIn("--save-result", command)
        self.assertNotIn("--attention-backend", command)
        self.assertEqual(command[command.index("--max-concurrency") + 1], "40")

    def test_dry_run_never_launches_or_contacts_server_or_creates_output(self):
        for stage in ("serve", "bench"):
            argv = [
                "runner",
                stage,
                "--config",
                str(self.config),
                "--backend",
                "STATIC_FP8_TRITON",
                "--run-dir",
                str(self.args.run_dir),
                "--dry-run",
            ]
            with (
                patch.object(sys, "argv", argv),
                contextlib.redirect_stdout(io.StringIO()),
                patch.object(
                    runner, "run_logged", side_effect=AssertionError("launched")
                ),
                patch.object(
                    runner, "check_server", side_effect=AssertionError("network")
                ),
            ):
                self.assertEqual(runner.main(), 0)
            self.assertFalse(self.args.run_dir.exists())

    def test_config_rejects_unknown_fields_invalid_types_and_lengths(self):
        for change in (
            {"dtype": "bfloat16"},
            {"max_concurrency": False},
            {"block_size": 8},
            {"num_prompts": -1},
            {"enforce_eager": "false"},
            {"max_model_len": 4096},
        ):
            with self.subTest(change=change):
                self.config.write_text(json.dumps({"model": "local", **change}))
                with self.assertRaises(ValueError):
                    runner.load_config(self.config)

    def test_mismatched_serving_manifest_is_rejected_before_any_io_to_server(self):
        plan, _ = runner.build_plan(self.args)
        self.args.run_dir.mkdir()
        saved = {**plan, "backend": "FLASHINFER"}
        (self.args.run_dir / "serve.json").write_text(json.dumps(saved))
        with (
            patch.object(runner.os, "kill", side_effect=AssertionError("PID query")),
            patch.object(
                runner.urllib.request, "urlopen", side_effect=AssertionError("network")
            ),
            self.assertRaisesRegex(ValueError, "backend"),
        ):
            runner.check_server(plan)

    def test_runtime_environment_does_not_mutate_parent(self):
        with patch.dict(
            os.environ, {"ELASTICKV_EVAL_BASELINE_RUNTIME": "1", "BASE_EXEC_DEBUG": "1"}
        ):
            env = launcher.runtime_environment(self.args.wheel_package)
            self.assertNotIn("ELASTICKV_EVAL_BASELINE_RUNTIME", env)
            self.assertNotIn("BASE_EXEC_DEBUG", env)
            self.assertEqual(os.environ["BASE_EXEC_DEBUG"], "1")
            self.assertEqual(env["VLLM_KV_CACHE_LAYOUT"], "NHD")
            self.assertEqual(
                Path(env["PATH"].split(os.pathsep)[0]), Path(sys.executable).parent
            )
            with patch.dict(os.environ, env, clear=True):
                again = launcher.runtime_environment(self.args.wheel_package)
            self.assertEqual(again["PATH"], env["PATH"])

    def test_generic_launcher_dry_run_never_execs(self):
        argv = [
            "launcher",
            "--dry-run",
            "--",
            "serve",
            "local",
            "--attention-backend",
            "FLASHINFER",
        ]
        with (
            patch.object(sys, "argv", argv),
            contextlib.redirect_stdout(io.StringIO()),
            patch.object(launcher, "inspect_binding", return_value={}),
            patch.object(launcher.os, "execve", side_effect=AssertionError("exec")),
        ):
            launcher.main()

    def test_check_executes_runtime_validation_not_just_metadata(self):
        argv = ["launcher", "--check", "--wheel-package", str(self.args.wheel_package)]
        output = io.StringIO()
        with (
            patch.object(sys, "argv", argv),
            contextlib.redirect_stdout(output),
            patch.object(launcher, "inspect_binding", return_value={}),
            patch.object(launcher, "inspect_toolchain", return_value={}),
            patch.object(
                launcher, "check_runtime_binding", return_value={"exit_code": 0}
            ) as check,
        ):
            launcher.main()
        check.assert_called_once_with(self.args.wheel_package)
        self.assertEqual(
            json.loads(output.getvalue())["runtime_binding"]["exit_code"], 0
        )

    def test_incomplete_or_nonfinite_results_are_not_valid_measurements(self):
        metrics = {
            name: 1.0
            for name in (
                "native_preempt_count",
                "duration",
                "output_throughput",
                "mean_ttft_ms",
                "p90_ttft_ms",
                "mean_tpot_ms",
                "p90_tpot_ms",
            )
        }
        valid = {"completed": 600, "failed": 0, **metrics}
        self.assertTrue(runner.valid_result(valid, 600))
        for change in (
            {"completed": 599},
            {"failed": 1},
            {"native_preempt_count": None},
            {"mean_ttft_ms": float("nan")},
        ):
            self.assertFalse(runner.valid_result({**valid, **change}, 600))


class ToolchainTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.home = Path(temporary.name)
        for relative in (
            "bin/nvcc",
            "bin/ninja",
            "bin/c++",
            "include/cuda.h",
            "include/cuda_runtime.h",
            "lib64/libcudart.so",
            "lib64/stubs/libcuda.so",
        ):
            path = self.home / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
            path.chmod(0o755)
        self.env = {"CUDA_HOME": str(self.home), "PATH": str(self.home / "bin")}

    def versions(self, command, **kwargs):
        self.assertEqual(command[-1], "--version")  # never compile even a dummy source
        return (
            "Cuda compilation tools, release 12.8, V12.8.61"
            if command[0].endswith("nvcc")
            else "CPU build tool 1.0"
        )

    def test_existing_toolkit_and_minor_difference_are_reported_without_compiling(self):
        before = self.env.copy()
        with (
            patch.object(
                launcher.subprocess, "check_output", side_effect=self.versions
            ),
            patch.object(
                launcher.importlib.metadata, "version", return_value="2.9.1+cu129"
            ),
        ):
            report = launcher.inspect_toolchain(self.env)
        self.assertEqual(report["cuda_home"], str(self.home))
        self.assertEqual(report["cuda_version"], "12.8")
        self.assertTrue(report["minor_version_mismatch"])
        self.assertEqual(self.env, before)

    def test_missing_toolkit_rejected_before_running_commands(self):
        with (
            patch.object(launcher.subprocess, "check_output") as command,
            self.assertRaisesRegex(ValueError, "Missing CUDA toolkit"),
        ):
            launcher.inspect_toolchain({"CUDA_HOME": str(self.home / "absent")})
        command.assert_not_called()

    def test_incomplete_toolkit_rejected(self):
        (self.home / "include/cuda_runtime.h").unlink()
        with self.assertRaisesRegex(ValueError, "Incomplete CUDA toolkit"):
            launcher.inspect_toolchain(self.env)

    def test_cuda_major_mismatch_rejected(self):
        with (
            patch.object(
                launcher.subprocess, "check_output", return_value="release 13.0,"
            ),
            patch.object(
                launcher.importlib.metadata, "version", return_value="2.9.1+cu129"
            ),
            self.assertRaisesRegex(ValueError, "major differs"),
        ):
            launcher.inspect_toolchain(self.env)

    def test_actual_flashinfer_cuda_lookup_reproduces_job_error_on_cpu(self):
        # Execute only the installed get_cuda_path function, not FlashInfer's
        # package initializer, compilation context, driver or JIT builder.
        source = (
            Path(sys.prefix)
            / "lib"
            / f"python{sys.version_info.major}.{sys.version_info.minor}"
            / "site-packages/flashinfer/jit/cpp_ext.py"
        )
        if not source.is_file():
            self.skipTest("requires the existing FlashInfer source")
        function = next(
            n
            for n in ast.parse(source.read_text()).body
            if isinstance(n, ast.FunctionDef) and n.name == "get_cuda_path"
        )
        namespace = {"functools": functools, "os": os, "subprocess": subprocess}
        exec(
            compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"),
            namespace,
        )
        lookup = namespace["get_cuda_path"]
        with (
            patch.dict(os.environ, {"PATH": ""}, clear=True),
            patch.object(
                subprocess, "run", return_value=subprocess.CompletedProcess([], 1)
            ),
            patch.object(os.path, "exists", return_value=False),
            self.assertRaisesRegex(RuntimeError, "Could not find nvcc"),
        ):
            lookup()
        with patch.dict(os.environ, self.env, clear=True):
            self.assertEqual(lookup(), str(self.home))


class RegistryImportTests(unittest.TestCase):
    def test_actual_registry_import_with_package_initializer_excluded(self):
        # Isolate the registry here. RuntimeBindingTests separately exercises
        # the normal package initializer; full backend import remains gated.
        # Import the real registry/logger/import_utils under a bounded package
        # namespace, with real CPU torch and all device operations forbidden.
        script = r"""
import importlib.abc, importlib.machinery, importlib.util, json, sys, types
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import torch
class Boundary(BaseException): pass
def denied(*args, **kwargs): raise Boundary("CUDA/NVML API forbidden")
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if (fullname.split(".")[0] in ("triton", "flashinfer", "amdsmi")
            or fullname.startswith(("vllm.platforms", "vllm.triton_utils",
                                    "vllm.third_party.pynvml"))):
            raise Boundary(fullname)
        if fullname.startswith("vllm."):
            spec=importlib.machinery.PathFinder.find_spec(fullname,path)
            if spec and isinstance(spec.loader,importlib.machinery.ExtensionFileLoader):
                raise Boundary(fullname)
        return None
sys.meta_path.insert(0,Guard())
with ExitStack() as stack:
    for name in ("_lazy_init","is_available","device_count","get_device_capability",
                 "get_device_properties","current_device","set_device","synchronize","init"):
        stack.enter_context(patch.object(torch.cuda,name,denied))
    for name in dir(torch._C):
        if name.startswith("_cuda_") and callable(getattr(torch._C,name)):
            stack.enter_context(patch.object(torch._C,name,denied))
    nvml=sys.modules.get("pynvml")
    if nvml:
        for name in dir(nvml):
            if (name.startswith("nvml") and callable(getattr(nvml,name))
                and not isinstance(getattr(nvml,name),type)):
                stack.enter_context(patch.object(nvml,name,denied))
    root=Path(sys.argv[1])
    package=types.ModuleType("vllm")
    package.__path__=[str(root/"vllm")]
    package.__spec__=importlib.machinery.ModuleSpec("vllm",loader=None,is_package=True)
    sys.modules["vllm"]=package
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    backend=AttentionBackendEnum["STATIC_FP8_TRITON"]
    print(json.dumps({"path":backend.get_path(),
        "registry":sys.modules[AttentionBackendEnum.__module__].__file__,
        "backend_spec":importlib.util.find_spec(backend.get_path(False)).origin}))
"""
        env = {
            **os.environ,
            "PYTHONNOUSERSITE": "1",
            "CUDA_VISIBLE_DEVICES": "",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        env.pop("STATIC_FP8_TRITON_RUNTIME", None)
        env.pop("ELASTICKV_EVAL_BASELINE_RUNTIME", None)
        env.pop("PYTHONPATH", None)
        result = subprocess.run(
            [sys.executable, "-B", "-c", script, str(ROOT)],
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        )
        data = json.loads(result.stdout)
        self.assertEqual(
            data["path"],
            "vllm.v1.attention.backends.static_fp8_triton.StaticFP8TritonBackend",
        )
        self.assertEqual(
            Path(data["registry"]), ROOT / "vllm/v1/attention/backends/registry.py"
        )
        self.assertEqual(
            Path(data["backend_spec"]),
            ROOT / "vllm/v1/attention/backends/static_fp8_triton.py",
        )


class RuntimeBindingTests(unittest.TestCase):
    def setUp(self):
        self.wheel = (
            Path(sys.prefix)
            / "lib"
            / f"python{sys.version_info.major}.{sys.version_info.minor}"
            / "site-packages/vllm"
        )
        if not (self.wheel / "_C.abi3.so").is_file():
            self.skipTest("requires the installed vLLM 0.15.0 wheel (no GPU needed)")
        spec = importlib.util.spec_from_file_location(
            "static_fp8_hook_test", ROOT / "tools/static_fp8_runtime/sitecustomize.py"
        )
        self.hook = importlib.util.module_from_spec(spec)
        with patch.dict(os.environ, {"STATIC_FP8_TRITON_RUNTIME": "0"}):
            spec.loader.exec_module(self.hook)

    def test_audited_scm_marker_and_release_are_distinct_from_wheel_version(self):
        for source_version in ("0.1.dev12+gaf124bcd3", "0.15.0"):
            self.assertEqual(
                self.hook.validate_versions(ROOT, self.wheel, source_version), "0.15.0"
            )

    def test_unknown_source_version_requires_review(self):
        with self.assertRaisesRegex(RuntimeError, "Unreviewed vLLM source"):
            self.hook.validate_versions(ROOT, self.wheel, "0.99.0")

    def test_wrong_installed_release_is_still_rejected(self):
        wrong = SimpleNamespace(version="0.16.0", metadata={"Name": "vllm"})
        with (
            patch.object(
                self.hook.importlib.metadata, "PathDistribution", return_value=wrong
            ),
            self.assertRaisesRegex(RuntimeError, "0.15.0 wheel"),
        ):
            self.hook.validate_versions(ROOT, self.wheel, "0.1.dev12+gaf124bcd3")

    def test_native_wrapper_mismatch_is_still_rejected(self):
        original = Path.read_bytes

        def changed(path):
            return (
                b"unaudited interface"
                if path == ROOT / "vllm/_custom_ops.py"
                else original(path)
            )

        with (
            patch.object(Path, "read_bytes", changed),
            self.assertRaisesRegex(RuntimeError, "native-call wrapper differs"),
        ):
            self.hook.validate_versions(ROOT, self.wheel, "0.1.dev12+gaf124bcd3")

    def test_actual_formal_hook_and_initializer_with_device_access_forbidden(self):
        report = launcher.check_runtime_binding(self.wheel)
        self.assertEqual(report["exit_code"], 0)
        self.assertEqual(Path(report["source_module"]), ROOT / "vllm/__init__.py")
        self.assertEqual(Path(report["version_module"]), ROOT / "vllm/version.py")
        generated = ROOT / "vllm/_version.py"
        if not generated.exists():
            generated = self.wheel / "_version.py"
        self.assertEqual(Path(report["generated_version_module"]), generated)
        self.assertEqual(Path(report["native_extension"]), self.wheel / "_C.abi3.so")
        self.assertTrue(report["device_apis_guarded"])
        self.assertFalse(report["cuda_initialized"])
        self.assertFalse(report["nvml_initialized"])
        self.assertFalse(report["native_extension_loaded"])

    def test_formal_hook_exit_78_fails_the_cpu_check(self):
        failed = subprocess.CompletedProcess([], 78, "", "[StaticFP8Runtime][FATAL]")
        with (
            patch.object(launcher.subprocess, "run", return_value=failed),
            self.assertRaisesRegex(ValueError, "exit 78"),
        ):
            launcher.check_runtime_binding(self.wheel)


if __name__ == "__main__":
    unittest.main()
