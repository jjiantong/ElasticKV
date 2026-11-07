"""CPU-only entry-point checks. No vLLM engine, driver or network is started."""

import contextlib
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


class RegistryImportTests(unittest.TestCase):
    def test_actual_registry_import_with_package_initializer_excluded(self):
        # Normal vllm.__init__ enters torch._inductor/Triton; backend import
        # enters platform/driver detection. Those remain static-only here.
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


if __name__ == "__main__":
    unittest.main()
