import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
import unittest
import zipfile

from scripts.checkpoint import check_checkpoint
from scripts.h2_experiment import ROOT, archive, check_headroom, config_for, profiled_launch, run_logged
from scripts.h2_metrics import SPEC_COUNTS, SPEC_POSITION, capture, speculative_by_scenario
from server.router import first_token


class H2DiagnosticsTests(unittest.TestCase):
    def test_independent_configs(self):
        expected = [(16, 2048, ["S4", "S2"]), (32, 2048, ["S4", "S2"]), (32, 4096, ["S4", "S2"]),
                    (32, 8192, ["S4", "S2"]), (16, 4096, ["S2"]), (16, 8192, ["S2"])]
        for index, (sequences, batch, scenarios) in enumerate(expected):
            self.assertEqual(config_for(f"H2.{index}"), dict(max_num_seqs=sequences,
                             max_num_batched_tokens=batch, scenarios=scenarios))

    def test_h3_settings_change_only_one_scheduling_knob(self):
        expected = [(48, .90, "S4"), (64, .90, "S4"), (32, .93, "S2"), (32, .95, "S2")]
        control = config_for("H2.1")
        for number, (sequences, memory, scenario) in enumerate(expected, 1):
            case = config_for(f"H3.{number}")
            self.assertEqual(case["max_num_batched_tokens"], control["max_num_batched_tokens"])
            self.assertEqual((case["max_num_seqs"], case["gpu_mem_util"], case["scenarios"]),
                             (sequences, memory, [scenario]))
            self.assertEqual(sum((sequences != control["max_num_seqs"], memory != .90)), 1)

    def test_h3_headroom_uses_peak_samples_and_requires_both_gpus(self):
        ready = [["0", "15360", "14200"], ["1", "15360", "14300"]]
        self.assertEqual(check_headroom(ready, 768), {"0": 1160, "1": 1060})
        with TemporaryDirectory() as temp:
            path = Path(temp) / "gpu_util.csv"
            header = "gpu_index,memory_used_mib\n"
            path.write_text(header + "0,14400\n1,14400\n0,14500\n")
            self.assertEqual(check_headroom(ready, 768, path), {"0": 860, "1": 960})
            path.write_text(header + "0,14400\n1,14600\n")
            with self.assertRaisesRegex(RuntimeError, "below 768"):
                check_headroom(ready, 768, path)
            path.write_text(header + "0,14400\n1,\n")
            with self.assertRaisesRegex(RuntimeError, "missing"):
                check_headroom(ready, 768, path)

    def test_h4_profiles_change_one_setting_relative_to_the_control(self):
        expected = [dict(router_policy=policy) for policy in ("tokens", "hybrid", "kv", "prefix")]
        expected.extend((dict(long_prefill_token_threshold=1024), dict(max_num_active_seqs=10), dict(ngram_tokens=2)))
        control = config_for("H4.0")
        self.assertEqual({key: control[key] for key in ("max_num_seqs", "max_num_batched_tokens")},
                         {key: config_for("H2.1")[key] for key in ("max_num_seqs", "max_num_batched_tokens")})
        self.assertEqual((control["router_policy"], control["gpu_mem_util"]), ("requests", .90))
        for number, changes in enumerate(expected, 1):
            case = config_for(f"H4.{number}")
            self.assertEqual({key: value for key, value in case.items()
                              if key != "scenarios" and value != control.get(key)}, changes)

    def test_h4_startup_rejects_mismatched_speculative_config(self):
        config = config_for("H4.7")
        spec = {"method": "ngram", "num_speculative_tokens": 2, "prompt_lookup_min": 2, "prompt_lookup_max": 4}
        args = dict(max_num_seqs=32, max_num_batched_tokens=2048, max_model_len=8192,
                    gpu_memory_utilization=.90, speculative_config=spec)
        with TemporaryDirectory() as temp:
            output = Path(temp)
            for index in range(2):
                (output / f"replica_{index}.log").write_text(
                    f"non-default args: {args!r}\nGPU KV cache size: 44,032 tokens\n")
            self.assertEqual(len(profiled_launch(output, config)), 2)
            spec["method"] = "eagle3"
            (output / "replica_1.log").write_text(f"non-default args: {args!r}\nGPU KV cache size: 44,032 tokens\n")
            with self.assertRaisesRegex(RuntimeError, "Replica 1.*n-gram"):
                profiled_launch(output, config)

    def test_h5_profiles_isolate_changes(self):
        control = config_for("H4.7")
        changes = [dict(ngram_tokens=width) for width in (3, 4, 5)]
        changes.extend((dict(ngram_lookup_min=3), dict(router_policy="tokens"),
                        dict(max_num_batched_tokens=4096), dict(router_adaptive=1)))
        for i, expected in enumerate(changes, 1):
            self.assertEqual(config_for(f"H5.{i}"), {**control, **expected})
        self.assertEqual(config_for("H5.8"), {**config_for("H4.0"), "router_adaptive": 1})

    def test_h6_profiles_and_compressed_tensor_metadata(self):
        control = config_for("H6.1")
        self.assertEqual(control, config_for("H4.0"))
        self.assertEqual(config_for("H6.6"), {**control, "quantization": "compressed-tensors"})
        self.assertEqual(config_for("H6.7"), {**config_for("H5.7"), "router_estimator": "v2"})
        self.assertEqual(config_for("H6.8"), {**config_for("H5.5"), "router_estimator": "v2"})
        self.assertNotIn("max_num_seqs", config_for("H6.5"))
        weights = {"type": "int", "num_bits": 4, "group_size": 128, "symmetric": True}
        metadata = {"model_type": "qwen3", "num_hidden_layers": 36, "hidden_size": 4096,
                    "quantization_config": {"quant_method": "compressed-tensors", "format": "pack-quantized",
                                            "config_groups": {"group_0": {"weights": weights}}}}
        with TemporaryDirectory() as temp:
            path = Path(temp)
            config = path / "config.json"
            config.write_text(json.dumps(metadata))
            check_checkpoint(path, "compressed-tensors")
            weights["num_bits"] = 8
            config.write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, "group-128 INT4"):
                check_checkpoint(path, "compressed-tensors")

    def test_h63_parses_nested_enums_and_checks_effective_compilation(self):
        config = config_for("H6.3")
        model = "weights/<DynamicShapesType.BACKED: 'backed'>"
        log = (
            f"non-default args: {{'model': {model!r}, 'max_num_seqs': 32, 'max_num_batched_tokens': 2048, "
            "'max_model_len': 8192, 'gpu_memory_utilization': 0.9, "
            "'compilation_config': {'cudagraph_mode': <CUDAGraphMode.NONE: 0>, "
            "'dynamic_shapes_config': {'type': <DynamicShapesType.BACKED: 'backed'>}}}\n"
            "compilation_config={'mode': <CompilationMode.VLLM_COMPILE: 3>, "
            "'cudagraph_mode': <CUDAGraphMode.NONE: 0>}\nGPU KV cache size: 44,032 tokens\n"
        )
        with TemporaryDirectory() as temp:
            path = Path(temp)
            for index in range(2):
                (path / f"replica_{index}.log").write_text(log, encoding="utf-8")
            profiles = profiled_launch(path, config)
            self.assertEqual(len(profiles), 2)
            for profile in profiles:
                args = profile["args"]
                self.assertEqual(args["model"], model)
                self.assertEqual(args["compilation_config"], {
                    "cudagraph_mode": "NONE", "dynamic_shapes_config": {"type": "BACKED"},
                })
            replica = path / "replica_1.log"
            self.assertEqual(replica.read_text(encoding="utf-8"), log)
            replica.write_text(log.replace("<CompilationMode.VLLM_COMPILE: 3>", "<CompilationMode.NONE: 0>"),
                               encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "Replica 1.*retaining compilation"):
                profiled_launch(path, config)

    def test_h62_parses_nested_enums_and_requires_eager(self):
        config = config_for("H6.2")
        log = (
            "non-default args: {'max_num_seqs': 32, 'max_num_batched_tokens': 2048, "
            "'max_model_len': 8192, 'gpu_memory_utilization': 0.9, 'enforce_eager': True, "
            "'compilation_config': {'mode': <CompilationMode.NONE: 0>, "
            "'dynamic_shapes_config': {'type': <DynamicShapesType.BACKED: 'backed'>}}}\n"
            "GPU KV cache size: 44,032 tokens\n"
        )
        with TemporaryDirectory() as temp:
            path = Path(temp)
            for index in range(2):
                (path / f"replica_{index}.log").write_text(log, encoding="utf-8")
            profiles = profiled_launch(path, config)
            self.assertEqual([profile["args"]["enforce_eager"] for profile in profiles], [True, True])
            replica = path / "replica_1.log"
            replica.write_text(log.replace("'enforce_eager': True", "'enforce_eager': False"), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "Replica 1.*eager execution"):
                profiled_launch(path, config)

    def test_h65_accepts_direct_fp16(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)
            (path / "replica_0.log").write_text(
                "non-default args: {'tensor_parallel_size': 2, 'dtype': 'half'}\n"
                "GPU KV cache size: 65,536 tokens\n"
            )
            profiles = profiled_launch(path, config_for("H6.5"))
            self.assertEqual([profile["kv_capacity_tokens"] for profile in profiles], [65536])

    def test_speculation_counters_exclude_prior_work_and_check_window_bounds(self):
        samples = []
        for replica in range(2):
            for at, counts in ((9, (10, 30, 5, 3, 1, 1)), (20.5, (20, 60, 15, 8, 5, 2)),
                               (29, (30, 90, 20, 10, 7, 3))):
                metrics = [{"name": name, "labels": "", "value": value}
                           for name, value in zip(SPEC_COUNTS, counts[:3])]
                metrics.extend({"name": SPEC_POSITION, "labels": f'{{position="{index}"}}', "value": value}
                               for index, value in enumerate(counts[3:]))
                samples.append(json.dumps({"timestamp_unix": at, "replica": replica, "metrics": metrics}))
        with TemporaryDirectory() as temp:
            path = Path(temp) / "replica_metrics.jsonl"
            path.write_text("\n".join(samples))
            report = speculative_by_scenario(path, {"S3": {"start_ts": 10, "end_ts": 20},
                                                    "S1": {"start_ts": 25, "end_ts": 30}}, 3)
        self.assertEqual([entry["status"] for entry in report["S3"]], ["bracketed", "bracketed"])
        self.assertEqual(report["S3"][0]["drafted_tokens"], 30)
        self.assertEqual(report["S3"][0]["acceptance_rate"], 1 / 3)
        self.assertEqual(report["S3"][0]["accepted_per_draft_by_position"], [.5, .4, .1])
        self.assertEqual(report["S1"][0]["status"], "partial tail")

    def test_sse_first_content_handles_split_chunks(self):
        buffer = bytearray()
        self.assertFalse(first_token(buffer, b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n'))
        self.assertFalse(first_token(buffer, b'data: {"choices":[{"delta":'))
        self.assertTrue(first_token(buffer, b'{"content":"hello"}}]}\n'))

    def test_capture_both_replicas_with_raw_metrics_and_router_stats(self):
        stop = Event()
        sample = 'vllm:num_requests_running{engine="0"} 2\nvllm:num_preemptions_total 7\n'

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/stats":
                    body = '{"in_flight": 4}'
                    stop.set()
                else:
                    body = sample
                self.send_response(200)
                self.end_headers()
                self.wfile.write(body.encode())

            def log_message(self, *_args):
                pass

        with TemporaryDirectory() as temp, ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}"
                output = Path(temp)
                capture(output, [url, url], url, stop)
                structured = [json.loads(line) for line in (output / "replica_metrics.jsonl").read_text().splitlines()]
                self.assertEqual([line["replica"] for line in structured], [0, 1])
                self.assertEqual(structured[0]["metrics"][1]["value"], 7.0)
                self.assertEqual(json.loads((output / "router_metrics.jsonl").read_text())["stats"]["in_flight"], 4)
                for line in (output / "prometheus_raw.jsonl").read_text().splitlines():
                    self.assertEqual(json.loads(line)["text"], sample)
            finally:
                server.shutdown()
                thread.join()

    def test_archive_integrity_and_exclusions(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "H2.1-fixture"
            path.mkdir()
            (path / "run.json").write_text("{}")
            (path / "venv").mkdir()
            (path / "venv/credentials.json").write_text("secret")
            (path / "replica_0.log").write_text("download https://example.org/x?token=test-fixture-secret")
            zipped = archive(path)
            self.assertEqual(zipped.with_suffix(".zip.sha256").read_text().split()[0],
                             hashlib.sha256(zipped.read_bytes()).hexdigest())
            with zipfile.ZipFile(zipped) as contents:
                self.assertIsNone(contents.testzip())
                self.assertEqual(set(contents.namelist()), {"run.json", "replica_0.log"})
                self.assertNotIn(b"test-fixture-secret", contents.read("replica_0.log"))

    def test_startup_profiles_use_observed_capacity_and_limits(self):
        config = config_for("H2.1")
        with TemporaryDirectory() as temp:
            output = Path(temp)
            for n in range(2):
                (output / f"replica_{n}.log").write_text(
                    "non-default args: {'max_num_seqs': 32, 'max_num_batched_tokens': 2048, 'max_model_len': 8192}\n"
                    "GPU KV cache size: 48,640 tokens\n"
                )
            self.assertEqual([p["kv_capacity_tokens"] for p in profiled_launch(output, config)], [48640, 48640])
            with self.assertRaisesRegex(RuntimeError, "differ"):
                profiled_launch(output, config_for("H2.0"))

    @unittest.skipUnless(sys.platform == "linux", "process-group cleanup is Linux specific")
    def test_timeout_reaps_stage(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)
            log = path / "timeout.log"
            code = "import os, time; print(os.getpid(), flush=True); time.sleep(60)"
            with self.assertRaises(TimeoutError):
                run_logged([sys.executable, "-c", code], log, os.environ.copy(), .8)
            pid = int(log.read_text())
            with self.assertRaises(ProcessLookupError):
                os.kill(pid, 0)

    @unittest.skipUnless(sys.platform == "linux", "Benchmark shell wrapper uses Linux utilities")
    def test_screening_executes_only_selected_scenario_without_quality_or_score(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for file in ("scripts/run_all.sh", "scripts/gpu_monitor.py", "configs/default.env"):
                dest = root / file
                dest.parent.mkdir(exist_ok=True)
                shutil.copyfile(ROOT / file, dest)
            sentinel = root / "unused.py"
            sentinel.write_text("raise AssertionError('Quality and scoring are disabled for screening')\n")
            baseline = root / "baseline.json"
            baseline.write_text("{}")
            smi = root / "nvidia-smi"
            smi.write_text("#!/bin/sh\nprintf '0, 50, 1000\\n1, 50, 1000\\n'\n")
            smi.chmod(0o755)
            loadgen = root / "loadgen.py"
            loadgen.write_text(
                "import json, sys, time\n"
                "args = sys.argv[1:]\n"
                "scenario = args[args.index('--scenarios') + 1]\n"
                "print(f'== {scenario}: window 1 s', flush=True)\n"
                "time.sleep(.2)\n"
                "print(f'   {scenario}: 0 requests, {{}}', flush=True)\n"
                "with open(args[args.index('--out') + 1], 'w') as f:\n"
                "    json.dump({'records': {scenario: []}, 'windows_s': {scenario: 1}}, f)\n"
            )
            env = {**os.environ, "SCENARIOS": "S1", "RUN_QUALITY": "0",
                   "PATH": str(root) + os.pathsep + os.environ["PATH"], "PYTHON_BIN": sys.executable,
                   "QUALITY_SCRIPT": str(sentinel), "SCORE_SCRIPT": str(sentinel),
                   "BASELINE_JSON": str(baseline), "LOADGEN_SCRIPT": str(loadgen),
                   "RESULTS_DIR": str(root / "results"), "CONFIG_FILE": ""}
            serving = root / "observed.env"
            serving.write_text("MAX_MODEL_LEN=40960\nMAX_NUM_BATCHED_TOKENS=4096\n")
            env["SERVING_ENV_FILE"] = str(serving)
            subprocess.run(["bash", "scripts/run_all.sh", "test"], env=env, cwd=root,
                           check=True, capture_output=True, timeout=15)
            result = root / "results/test"
            self.assertEqual(list(json.loads((result / "run.json").read_text())["records"]), ["S1"])
            self.assertFalse((result / "quality.json").exists())
            self.assertNotIn("SCORE:", (result / "score.log").read_text())
            active = (result / "active.env").read_text()
            self.assertIn("SCENARIOS=S1\n", active)
            self.assertIn("MAX_MODEL_LEN=40960\n", active)
            self.assertIn("MAX_NUM_BATCHED_TOKENS=4096\n", active)
            self.assertNotIn("MAX_NUM_SEQS=", active)
            self.assertNotIn("BACKENDS=", active)
            blocked = subprocess.run(["bash", "scripts/run_all.sh", "full"],
                                     env={**env, "SCENARIOS": "S3,S1,S2,S4"}, cwd=root,
                                     capture_output=True, text=True, timeout=5)
            self.assertNotEqual(blocked.returncode, 0)
            self.assertIn("requires quality validation", blocked.stderr)

            quality = root / "quality.py"
            quality.write_text("import pathlib, sys\npathlib.Path(sys.argv[-1]).write_text('{}')\n")
            subprocess.run(["bash", "scripts/run_all.sh", "quality", "--quality-only"],
                           env={**env, "QUALITY_SCRIPT": str(quality), "LOADGEN_SCRIPT": str(sentinel),
                                "RUN_QUALITY": "1"}, cwd=root, check=True, capture_output=True, timeout=15)
            result = root / "results/quality"
            self.assertTrue((result / "quality.json").is_file())
            self.assertTrue((result / "gpu_util.csv").is_file())
            self.assertFalse((result / "run.json").exists())
            self.assertFalse((result / "score.log").exists())
