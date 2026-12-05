import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from scripts.h2_experiment import FP16_TP2_OVERRIDES, ROOT, config_for, profiled_launch, write_serving_env
from scripts.h2_metrics import SPEC_COUNTS, speculative_by_scenario


class H8TensorParallelTests(unittest.TestCase):
    def test_batch_overrides_must_be_in_vllm_log_and_control_defaults_stay_unreported(self):
        args = {"dtype": "half", "tensor_parallel_size": 2,
                "speculative_config": {"method": "ngram", "num_speculative_tokens": 2,
                                       "prompt_lookup_min": 2, "prompt_lookup_max": 4}}
        runtime = ("Initializing a V1 LLM engine with config: max_seq_len=40960, quantization=None\n"
                   "Using TRITON_ATTN attention backend out of potential backends: ['TRITON_ATTN', 'FLEX_ATTENTION'].\n"
                   "max_num_scheduled_tokens is set to 2048 based on the speculative decoding settings.\n"
                   "GPU KV cache size: 55,296 tokens\n")
        with TemporaryDirectory() as temp:
            launch = Path(temp)
            log = launch / "replica_0.log"
            output = launch / "active.env"
            log.write_text(f"non-default args: {args!r}\n" + runtime, encoding="utf-8")
            control = profiled_launch(launch, config_for("H7.3"))
            write_serving_env(output, {"profiles": control, "router_policy": None})
            report = output.read_text(encoding="utf-8")
            self.assertIn("MAX_MODEL_LEN=40960\n", report)
            self.assertIn("MAX_NUM_SCHEDULED_TOKENS=2048\n", report)
            self.assertIn("QUANT=none\n", report)
            for ignored in ("MAX_NUM_BATCHED_TOKENS", "MAX_NUM_SEQS", "ROUTER_POLICY"):
                self.assertNotIn(ignored + "=", report)

            for name, budget in (("H8.1", 4096), ("H8.2", 8192), ("H8.6", 1024)):
                config = config_for(name)
                with self.assertRaisesRegex(RuntimeError, "requested max_num_batched_tokens"):
                    profiled_launch(launch, config)
                reported = dict(args, max_num_batched_tokens=budget)
                log.write_text(f"non-default args: {reported!r}\n" + runtime, encoding="utf-8")
                profiles = profiled_launch(launch, config)
                write_serving_env(output, {"profiles": profiles, "router_policy": None})
                self.assertIn(f"MAX_NUM_BATCHED_TOKENS={budget}\n", output.read_text(encoding="utf-8"))

    def test_kernel_probes_require_active_dispatch_and_positive_pcie_init(self):
        args = {"dtype": "half", "tensor_parallel_size": 2,
                "speculative_config": {"method": "ngram", "num_speculative_tokens": 2,
                                       "prompt_lookup_min": 2, "prompt_lookup_max": 4}}
        base = f"non-default args: {args!r}\nGPU KV cache size: 55,296 tokens\n"
        with TemporaryDirectory() as temp:
            launch = Path(temp)
            log = launch / "replica_0.log"
            log.write_text(base + "Using TRITON_ATTN attention backend out of potential backends: ['FLEX_ATTENTION'].\n"
                           "Using ['CUSTOM', 'PYNCCL'] all-reduce backends (in dispatch order) for group 'tp:0' "
                           "out of potential backends: ['FLASHINFER_PCIE_IPC'].\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "requested attention backend"):
                profiled_launch(launch, config_for("H8.5a"))
            with self.assertRaisesRegex(RuntimeError, "FlashInfer PCIe IPC"):
                profiled_launch(launch, config_for("H8.5b"))

            log.write_text(base + "Using AttentionBackendEnum.FLEX_ATTENTION backend.\n", encoding="utf-8")
            [profile] = profiled_launch(launch, config_for("H8.5a"))
            self.assertEqual(profile["runtime"]["attention_backend"], "FLEX_ATTENTION")
            dispatch = ("Using ['FLASHINFER_PCIE_IPC', 'CUSTOM', 'PYNCCL'] all-reduce backends "
                        "(in dispatch order) for group 'tp:0'.\n")
            log.write_text(base + dispatch, encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "FlashInfer PCIe IPC"):
                profiled_launch(launch, config_for("H8.5b"))
            log.write_text(base + dispatch + "Initialized FlashInfer PCIe IPC all-reduce for TP2, "
                           "hidden_dim=4096, dtype=torch.float16, max_tokens=512.\n", encoding="utf-8")
            [profile] = profiled_launch(launch, config_for("H8.5b"))
            self.assertEqual(profile["runtime"]["tp_all_reduce_backends"][0], "FLASHINFER_PCIE_IPC")

    def test_direct_tp2_counts_one_engine_and_bounds_preemptions_independently(self):
        def sample(timestamp, count, spec):
            metrics = [{"name": "vllm:num_preemptions_total", "value": count}]
            metrics.extend({"name": key, "value": value} for key, value in zip(SPEC_COUNTS, spec))
            return json.dumps({"timestamp_unix": timestamp, "replica": 0, "metrics": metrics})

        with TemporaryDirectory() as temp:
            path = Path(temp) / "metrics.jsonl"
            path.write_text("\n".join([sample(8, 4, ()), sample(9, 5, (2, 4, 2)),
                                      sample(19, 7, (7, 14, 7)), sample(20, 8, ())]), encoding="utf-8")
            [engine] = speculative_by_scenario(path, {"S3": {"start_ts": 10, "end_ts": 20}}, 2, 1)["S3"]
            self.assertEqual(engine["acceptance_rate"], .5)
            self.assertEqual(engine["status"], "partial tail")
            self.assertEqual(engine["preemptions"], 3)
            self.assertEqual(engine["preemption_status"], "bracketed")

    @unittest.skipUnless(sys.platform == "linux", "The stack launcher uses Linux utilities")
    def test_shell_delivers_fp16_control_and_each_h8_override_to_vllm(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ("scripts/start.sh", "configs/default.env"):
                path = root / name
                path.parent.mkdir(exist_ok=True)
                shutil.copyfile(ROOT / name, path)
            python = root / "mock-python"
            python.write_text(
                f"#!{sys.executable}\n"
                "import json, os, pathlib, sys, time\n"
                "if sys.argv[1] == '-':\n"
                "    sys.stdin.read()\n"
                "elif sys.argv[1] == 'scripts/checkpoint.py':\n"
                "    print('/test/model')\n"
                "elif sys.argv[1] == 'scripts/cuda_driver.py':\n"
                "    assert os.environ['CUDA_VISIBLE_DEVICES'] == '0,1'\n"
                "    print('/test/cuda-link')\n"
                "elif 'vllm.entrypoints.cli.main' in sys.argv:\n"
                "    if pathlib.Path('/proc/self/fd/9').exists():\n"
                "        os.close(9)\n"
                "    pathlib.Path(os.environ['TEST_ARGS']).write_text(json.dumps({"
                "'args': sys.argv[1:], 'pcie': os.getenv('VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC'), "
                "'warmup_threads': os.getenv('VLLM_TRITON_JIT_WARMUP_NUM_THREADS'), "
                "'link_flags': os.getenv('FLASHINFER_EXTRA_LDFLAGS'), 'runtime_path': os.getenv('LD_LIBRARY_PATH')}))\n"
                "    time.sleep(2)\n",
                encoding="utf-8",
            )
            python.chmod(0o755)
            curl = root / "curl"
            curl.write_text("#!/bin/bash\nif [[ -s $TEST_ARGS ]]; then printf 200; else printf 503; fi\n", encoding="utf-8")
            curl.chmod(0o755)
            cases = {"H7.3": [], "H8.1": ["--max-num-batched-tokens", "4096"],
                     "H8.2": ["--max-num-batched-tokens", "8192"], "H8.3": [], "H8.4": [],
                     "H8.5a": ["--attention-backend", "FLEX_ATTENTION"], "H8.5b": [],
                     "H8.6": ["--max-num-batched-tokens", "1024"]}
            for name, extra in cases.items():
                with self.subTest(name=name):
                    config = config_for(name)
                    received = root / f"{name}.json"
                    # Restrict fixture environment so the host cannot inject unrelated launcher options.
                    env = {"PATH": str(root) + os.pathsep + os.environ["PATH"], "PYTHON_BIN": str(python),
                           "FP16_TP2_BASELINE_ARGS": "1", "QUANT": "none", "REPLICA_COUNT": "1",
                           "TENSOR_PARALLEL_SIZE": "2", "GPU_DEVICES": "0,1", "TEST_ARGS": str(received),
                           "FLASHINFER_EXTRA_LDFLAGS": "-Wl,--as-needed", "LD_LIBRARY_PATH": "/test/runtime-libraries",
                           "NGRAM_TOKENS": str(config["ngram_tokens"])}
                    env.update({variable: str(config[key]) for key, variable in FP16_TP2_OVERRIDES.items()
                                if key in config})
                    if name == "H7.3":
                        env["CHECKPOINT_PYTHON_BIN"] = str(python)
                    if name == "H8.1":
                        env["CHECKPOINT_PYTHON_BIN"] = "/bin/false"
                    run = subprocess.run(["bash", "scripts/start.sh"], cwd=root, env=env,
                                         check=True, capture_output=True, text=True, timeout=10)
                    if name == "H7.3":
                        self.assertIn("FP16 checkpoint prefetch ready", run.stdout)
                        self.assertNotIn("checkpoint preparation started", run.stdout)
                    if name == "H8.1":
                        self.assertIn("prefetch failed", run.stderr)
                        self.assertIn("checkpoint preparation completed", run.stdout)
                    actual = json.loads(received.read_text(encoding="utf-8"))
                    args = actual["args"]
                    spec = args.index("--speculative-config")
                    self.assertEqual(json.loads(args[spec + 1]), {
                        "method": "ngram", "num_speculative_tokens": config["ngram_tokens"],
                        "prompt_lookup_min": 2, "prompt_lookup_max": 4,
                    })
                    self.assertEqual(args[spec + 2:], extra)
                    self.assertEqual(actual["pcie"], "1" if name == "H8.5b" else None)
                    expected_flags = "-L/test/cuda-link -Wl,--as-needed" if name == "H8.5b" else "-Wl,--as-needed"
                    self.assertEqual(actual["link_flags"], expected_flags)
                    self.assertEqual(actual["runtime_path"], "/test/runtime-libraries")
                    self.assertIn(int(actual["warmup_threads"]), range(1, 5))
                    self.assertNotIn("--max-num-seqs", args)
                    self.assertNotIn("--max-model-len", args)
