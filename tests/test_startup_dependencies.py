from importlib.metadata import PackageNotFoundError
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from scripts.checkpoint import FP16_METADATA, FP16_REVISION, WEIGHT_INDEX, resolve_fp16
from scripts.h2_experiment import startup_remaining
from scripts.startup_dependencies import dependencies_ready, main


class StartupTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("packaging"), "Requires the packaging version parser used by vLLM")
    def test_reuses_compatible_dependencies_and_checks_reference_pins(self):
        installed = {"vllm": "0.34.0", "torch": "2.14.0+cu130", "pyarrow": "26.0.1"}
        requirements = ["vllm==0.34.0", "pyarrow"]
        with TemporaryDirectory() as temp:
            constraint = Path(temp) / "constraints.txt"
            constraint.write_text("torch==2.14.0\n", encoding="utf-8")
            with patch("scripts.startup_dependencies.version", side_effect=installed.__getitem__), \
                 patch("scripts.startup_dependencies.subprocess.run", return_value=SimpleNamespace(returncode=0)) as pip:
                self.assertTrue(dependencies_ready(requirements, str(constraint)))
                self.assertEqual(pip.call_args.args[0][-2:], ["pip", "check"])
                constraint.write_text("torch==2.13.0\n", encoding="utf-8")
                pip.reset_mock()
                self.assertFalse(dependencies_ready(requirements, str(constraint)))
                pip.assert_not_called()
            with patch("scripts.startup_dependencies.version", side_effect=PackageNotFoundError):
                self.assertFalse(dependencies_ready(requirements, str(constraint)))

    def test_installs_serving_and_benchmark_requirements_in_one_pass_on_miss(self):
        with patch("sys.argv", ["startup_dependencies.py", "0.34.0", "--benchmark"]), \
             patch("scripts.startup_dependencies.dependencies_ready", return_value=False), \
             patch("scripts.startup_dependencies.subprocess.run") as pip:
            main()
        pip.assert_called_once()
        self.assertEqual(pip.call_args.args[0][-5:], ["vllm==0.34.0", "aiohttp>=3.9", "uvloop", "wrapt", "pyarrow"])

    def test_complete_pinned_checkpoint_reuses_disk_and_partial_snapshot_downloads(self):
        with TemporaryDirectory() as temp:
            hub = Path(temp)
            path = hub / "models--Qwen--Qwen3-8B" / "snapshots" / FP16_REVISION
            path.mkdir(parents=True)
            shard = path / "model-00001-of-00001.safetensors"
            for name in FP16_METADATA:
                (path / name).write_text("{}", encoding="utf-8")
            (path / WEIGHT_INDEX).write_text(json.dumps({
                "metadata": {"total_size": 4}, "weight_map": {"weight": shard.name},
            }), encoding="utf-8")
            download = Mock(return_value=str(path))
            module = SimpleNamespace(constants=SimpleNamespace(HF_HUB_CACHE=str(hub)), snapshot_download=download)
            with patch.dict("sys.modules", {"huggingface_hub": module}):
                shard.write_bytes(b"abcd")
                self.assertEqual(resolve_fp16(None), path)
                download.assert_not_called()

                shard.write_bytes(b"ab")
                with self.assertRaisesRegex(ValueError, "missing checkpoint files"):
                    resolve_fp16(None)
                self.assertEqual(download.call_args.kwargs["revision"], FP16_REVISION)
                self.assertIs(download.call_args.kwargs["token"], False)

    def test_startup_budget_charges_elapsed_bootstrap_time(self):
        with patch("scripts.h2_experiment.time.monotonic", return_value=130):
            self.assertEqual(startup_remaining(100), 810)
        with patch("scripts.h2_experiment.time.monotonic", return_value=940):
            with self.assertRaises(TimeoutError):
                startup_remaining(100)
