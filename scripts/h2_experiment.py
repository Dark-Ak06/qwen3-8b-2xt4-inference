import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
from importlib.util import find_spec
import json
import os
from pathlib import Path
import re
from runpy import run_path
from shlex import quote
import signal
import socket
import subprocess
from shutil import disk_usage
import sys
from threading import Event
import time
from uuid import uuid4
import zipfile

from scripts.checkpoint import FP16_REPO, FP16_REVISION, PUBLIC_CHECKPOINTS, W8A8_MODES
from scripts.experiment_history import quality_passes, source_rows, update_history
from scripts.h2_metrics import capture, get, selected_gauges, speculative_by_scenario
from scripts.notebook_venv import ensure_venv


ROOT = Path(__file__).resolve().parents[1]
REFERENCE_CONSTRAINTS = ROOT / "configs/locks/h4.7.txt"
FULL = "S3,S1,S2,S4"
STARTUP_LIMIT_SECONDS = 840
SCENARIOS = tuple(FULL.split(","))
EXPERIMENT_ENV = {
    "gpu_mem_util": "GPU_MEM_UTIL",
    "router_policy": "ROUTER_POLICY",
    "long_prefill_token_threshold": "LONG_PREFILL_TOKEN_THRESHOLD",
    "max_num_active_seqs": "MAX_NUM_ACTIVE_SEQS",
    "ngram_tokens": "NGRAM_TOKENS",
    "ngram_lookup_min": "NGRAM_LOOKUP_MIN",
    "ngram_lookup_max": "NGRAM_LOOKUP_MAX",
    "router_adaptive": "ROUTER_ADAPTIVE",
    "router_estimator": "ROUTER_ESTIMATOR",
    "enforce_eager": "ENFORCE_EAGER",
    "disable_cudagraphs": "DISABLE_CUDAGRAPHS",
    "tensor_parallel_size": "TENSOR_PARALLEL_SIZE",
    "quantization": "QUANT",
    "w8a8_mode": "W8A8_MODE",
}
FP16_TP2_OVERRIDES = {
    "max_num_batched_tokens": "FP16_TP2_BATCHED_TOKENS",
    "attention_backend": "FP16_TP2_ATTENTION_BACKEND",
    "flashinfer_pcie_ipc": "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC",
}
PORTS = (8000, 8001, 8002)
ROUTER = "http://127.0.0.1:8000"
BACKENDS = tuple(f"http://127.0.0.1:{port}" for port in PORTS[1:])
INT8_KERNEL = "Selected CutlassInt8ScaledMMLinearKernel for CompressedTensorsW8A8Int8"
REPR_STRING = r"""(?:'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*")"""
LAUNCH_ARG_TOKEN = re.compile(
    rf"{REPR_STRING}|<(?:[A-Za-z_]\w*\.)+(?P<member>[A-Za-z_]\w*):\s*"
    rf"(?:{REPR_STRING}|-?\d+|None|True|False)>"
)
SECRET = re.compile(rb"(?i)(?:github_pat_[\w]{30,}|gh[pousr]_[\w]{30,}|hf_[\w]{30,}|"
                    rb"sk-[\w-]{30,}|KGAT_[\w-]{24,}|(?:AKIA|ASIA)[A-Z0-9]{16}|"
                    rb"https?://[^\s/]+:[^\s/@]+@|"
                    rb"(?:Authorization:\s*Bearer\s+|[?&](?:token|signature|X-Amz-Signature|X-Amz-Credential|X-Amz-Security-Token)=)[^\s\"'&]+)")
ARTIFACTS = {
    "active.env", "baseline.json", "benchmark_driver.log", "checkpoint.log", "checkpoint_path.txt",
    "checkpoint_prefetch.log", "startup_failure.log", "cuda_driver.log",
    "cleanup.json", "dependencies.log", "dependency_check.log", "diagnostic_report.md", "diagnostic_summary.json",
    "environment.json", "experiment_comparison.csv", "git_commit.txt", "gpu_monitor.log", "gpu_summary.txt",
    "gpu_util.csv", "install.log", "installed_packages.log", "loadgen.log", "organizer_sha256.json",
    "prometheus_raw.jsonl", "quality.json", "quality.log", "ready.json", "replica_0.log", "replica_1.log",
    "replica_metrics.jsonl", "requested_config.json", "router.log", "router_events.jsonl", "router_metrics.jsonl",
    "run.json", "scenario_timing.json", "score.log", "startup.log", "venv.log", "virtualenv.log",
    "virtualenv_install.log",
}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def config_for(name):
    path = ROOT / "configs/experiments" / f"{name}.json"
    config = json.loads(path.read_text())
    if not config["scenarios"] or set(config["scenarios"]) - set(SCENARIOS):
        raise ValueError(f"Invalid screening scenarios in {name}")
    if config.get("architecture") == "organizer_fp16_tp2":
        if config.keys() != {"architecture", "scenarios"}:
            raise ValueError("Organizer FP16 TP2 must use the original launch arguments.")
        return config
    if config.get("architecture") == "fp16_tp2_ngram":
        base = {"architecture", "scenarios", "ngram_tokens"}
        if config.keys() == base and config["ngram_tokens"] == 2:
            return config
        overrides = config.keys() - base
        if (not name.startswith("H8.") or not base <= config.keys()
                or not overrides <= FP16_TP2_OVERRIDES.keys()
                or config["ngram_tokens"] not in (1, 2, 3)
                or len(overrides) + (config["ngram_tokens"] != 2) != 1):
            raise ValueError("FP16 TP2 requires the organizer settings and at most one H8 override to the K2 control.")
        allowed = {"max_num_batched_tokens": (1024, 4096, 8192), "attention_backend": ("FLEX_ATTENTION",),
                   "flashinfer_pcie_ipc": (1,)}
        if any(config[key] not in allowed[key] for key in overrides):
            raise ValueError("Invalid FP16 TP2 experiment override.")
        return config
    seq, batch = config["max_num_seqs"], config["max_num_batched_tokens"]
    if type(seq) is not int or type(batch) is not int or not 0 < seq <= batch <= 8192:
        raise ValueError(f"Invalid scheduler limits in {name}")
    if "gpu_mem_util" in config and config["gpu_mem_util"] not in (0.90, 0.93, 0.95):
        raise ValueError(f"Unsupported GPU memory target in {name}")
    if config.get("router_policy", "requests") not in ("requests", "tokens", "kv", "prefix", "hybrid"):
        raise ValueError(f"Unsupported router policy in {name}")
    for field, limit in (("long_prefill_token_threshold", batch), ("max_num_active_seqs", seq), ("ngram_tokens", 5)):
        if field in config and (type(config[field]) is not int or not 0 < config[field] <= limit):
            raise ValueError(f"Invalid {field} in {name}")
    for flag in ("router_adaptive", "enforce_eager", "disable_cudagraphs", "disable_prefix_caching"):
        if flag in config and (type(config[flag]) is not int or config[flag] not in (0, 1)):
            raise ValueError(f"Invalid {flag} in {name}")
    if config.get("router_estimator", "legacy") not in ("legacy", "v2"):
        raise ValueError(f"Unsupported router estimator in {name}")
    if config.get("quantization", "awq") not in PUBLIC_CHECKPOINTS:
        raise ValueError(f"Expected a pinned public checkpoint in {name}")
    if type(tp := config.get("tensor_parallel_size", 1)) is not int or tp not in (1, 2):
        raise ValueError(f"Unsupported tensor-parallel configuration in {name}")
    if "w8a8_mode" in config and (config["w8a8_mode"] not in W8A8_MODES
                                  or config.get("quantization") != "compressed-tensors" or tp != 1):
        raise ValueError("H7 W8A8 requires compressed-tensors and independent replicas.")
    if tp == 2 and (config.get("router_adaptive") or config.get("router_policy", "requests") != "requests"
                    or "ngram_tokens" in config or "router_estimator" in config):
        raise ValueError("The direct TP2 comparison has no router or speculative decoding.")
    low, high = config.get("ngram_lookup_min", 2), config.get("ngram_lookup_max", 4)
    if type(low) is not int or type(high) is not int or not 1 <= low <= high:
        raise ValueError(f"Invalid n-gram lookup bounds in {name}")
    if "ngram_tokens" not in config and {"ngram_lookup_min", "ngram_lookup_max"} & config.keys():
        raise ValueError(f"N-gram lookup overrides require ngram_tokens in {name}")
    return config


def verify_organizers():
    hashes = {}
    for path in sorted((ROOT / "organizers").iterdir()):
        if path.is_file():
            expected = subprocess.check_output(["git", "show", f"5f82e72:organizers/{path.name}"], cwd=ROOT)
            observed = path.read_bytes()
            if expected != observed:
                raise RuntimeError(f"Organizer checksum mismatch for {path.name}")
            hashes[path.name] = hashlib.sha256(observed).hexdigest()
    if len(hashes) != 9:
        raise RuntimeError("Expected nine organizer files")
    return hashes


def stop_process(process, grace=25):
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        process.wait(timeout=5)
        return
    try:
        process.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=5)


def spawn(command, log, env):
    with log.open("x", encoding="utf-8") as stream:
        return subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)


def run_logged(command, log, env, timeout, server=None):
    process = spawn(command, log, env)
    deadline = time.monotonic() + timeout
    try:
        while process.poll() is None:
            if server is not None and server.poll() is not None:
                raise RuntimeError(f"Serving stack exited during benchmark. See {log}")
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Command timed out. See {log}")
            time.sleep(.2)
        if process.returncode:
            raise RuntimeError(f"Command exited {process.returncode}. See {log}")
    finally:
        stop_process(process)


def ports_free():
    for port in PORTS:
        with socket.socket() as sock:
            sock.settimeout(1)
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                return False
    return True


def gpu_state():
    result = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,name,compute_cap,driver_version,memory.total,memory.used",
         "--format=csv,noheader,nounits"], text=True, timeout=10,
    )
    return [[value.strip() for value in row] for row in csv.reader(result.splitlines())]


def gpu_idle():
    queried = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True, timeout=10,
    )
    return not queried.strip()


def wait_for(predicate, server, seconds, message):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if server is not None and server.poll() is not None:
            raise RuntimeError("Serving stack exited. Check launch/startup.log.")
        try:
            if predicate():
                return
        except OSError:
            pass
        time.sleep(1)
    raise TimeoutError(message)


def startup_remaining(started):
    remaining = STARTUP_LIMIT_SECONDS - (time.monotonic() - started)
    if remaining < 1:
        raise TimeoutError("The 14-minute managed startup deadline expired.")
    return remaining


def drained(backends=BACKENDS, router=ROUTER):
    if router and json.loads(get(router + "/stats"))["in_flight"]:
        return False
    for backend in backends:
        gauges = {sample["name"]: sample["value"] for sample in selected_gauges(get(backend + "/metrics"))}
        if any(gauges.get(f"vllm:num_requests_{phase}") != 0 for phase in ("running", "waiting")):
            return False
    return True


def observed_engine(log):
    engine = next((line for line in log.splitlines() if "LLM engine" in line and "with config:" in line), "")
    runtime = {}
    context = re.search(r"\bmax_seq_len=(\d+)", engine)
    if context:
        runtime["max_model_len"] = int(context[1])
    quantization = re.search(r"\bquantization=(\w+)", engine)
    if quantization and quantization[1] == "None":
        runtime["quantization"] = "none"
    prefix = re.search(r"\benable_prefix_caching=(True|False)", engine)
    if prefix:
        runtime["enable_prefix_caching"] = prefix[1] == "True"
    scheduled = re.search(r"\bmax_num_scheduled_tokens is set to (\d+)", log)
    if scheduled:
        runtime["max_num_scheduled_tokens"] = int(scheduled[1])
    attention = re.search(r"Using (?:AttentionBackendEnum\.([A-Z0-9_]+) backend|([A-Z0-9_]+) attention backend)\b", log)
    if attention:
        runtime["attention_backend"] = attention[1] or attention[2]
    collective = re.search(r"Using (\[[^\]\r\n]+\]) all-reduce backends .*? for group 'tp:0'", log)
    if collective:
        runtime["tp_all_reduce_backends"] = ast.literal_eval(collective[1])
    return runtime


def profiled_launch(launch, config):
    profiles = []
    baseline_limits = config.get("architecture") in ("organizer_fp16_tp2", "fp16_tp2_ngram")
    tp = 2 if baseline_limits else config.get("tensor_parallel_size", 1)
    for index in range(1 if tp == 2 else 2):
        log = (launch / f"replica_{index}.log").read_text(encoding="utf-8")
        line = next((line for line in log.splitlines() if "non-default args: " in line), None)
        capacity = re.search(r"GPU KV cache size: ([0-9,]+) tokens", log)
        if line is None or capacity is None:
            raise RuntimeError(f"Replica {index} did not log its launch settings and capacity.")
        recorded = line.split("non-default args: ", 1)[1]
        # Quote enum member names at any depth, leaving existing string literals intact.
        normalized = LAUNCH_ARG_TOKEN.sub(
            lambda match: repr(match["member"]) if match["member"] is not None else match[0], recorded
        )
        args = ast.literal_eval(normalized)
        runtime = observed_engine(log)
        if tp == 2 and (args.get("tensor_parallel_size") != 2 or args.get("dtype") != "half"):
            raise RuntimeError("Expected half-precision TP2 on both cards.")
        if not baseline_limits and any(args.get(key) != config[key] for key in ("max_num_seqs", "max_num_batched_tokens")):
            raise RuntimeError(f"Replica {index} scheduler limits differ from the experiment.")
        if baseline_limits and "max_num_batched_tokens" in config and args.get("max_num_batched_tokens") != config["max_num_batched_tokens"]:
            raise RuntimeError(f"Replica {index} did not apply the requested max_num_batched_tokens.")
        if "attention_backend" in config and runtime.get("attention_backend") != config["attention_backend"]:
            raise RuntimeError(f"Replica {index} did not select the requested attention backend.")
        if config.get("flashinfer_pcie_ipc") and (
            "Initialized FlashInfer PCIe IPC all-reduce for TP2, hidden_dim=4096, dtype=torch.float16" not in log
            or runtime.get("tp_all_reduce_backends", [])[:1] != ["FLASHINFER_PCIE_IPC"]
        ):
            raise RuntimeError(f"Replica {index} did not initialize and select FlashInfer PCIe IPC.")
        if "quantization" in config and args.get("quantization") != config["quantization"]:
            raise RuntimeError(f"Replica {index} quantization differs from the experiment.")
        if config.get("w8a8_mode"):
            if INT8_KERNEL not in log or args.get("attention_backend") != "TRITON_ATTN":
                raise RuntimeError(f"Replica {index} did not select CUTLASS INT8 and TRITON_ATTN.")
        elif config.get("quantization") == "compressed-tensors" and "Using MarlinLinearKernel for CompressedTensorsWNA16" not in log:
            raise RuntimeError(f"Replica {index} did not select the expected Marlin W4A16 kernel.")
        if config.get("enforce_eager") and args.get("enforce_eager") is not True:
            raise RuntimeError(f"Replica {index} did not apply eager execution.")
        if config.get("disable_prefix_caching") and args.get("enable_prefix_caching") is not False:
            raise RuntimeError(f"Replica {index} did not disable prefix caching.")
        if config.get("disable_cudagraphs"):
            compilation = next((line for line in log.splitlines() if "compilation_config=" in line), "")
            if "<CUDAGraphMode.NONE:" not in compilation or "<CompilationMode.VLLM_COMPILE:" not in compilation:
                raise RuntimeError(f"Replica {index} failed to disable CUDA Graphs while retaining compilation.")
        if "gpu_mem_util" in config and args.get("gpu_memory_utilization") != config["gpu_mem_util"]:
            raise RuntimeError(f"Replica {index} memory target differs from the experiment.")
        for option in ("long_prefill_token_threshold", "max_num_active_seqs"):
            if option in config and args.get(option) != config[option]:
                raise RuntimeError(f"Replica {index} did not apply {option}.")
        if "ngram_tokens" in config:
            proposed = args.get("speculative_config") or {}
            expected = {"method": "ngram", "num_speculative_tokens": config["ngram_tokens"],
                        "prompt_lookup_min": config.get("ngram_lookup_min", 2),
                        "prompt_lookup_max": config.get("ngram_lookup_max", 4)}
            if any(proposed.get(key) != value for key, value in expected.items()):
                raise RuntimeError(f"Replica {index} did not apply the requested n-gram configuration.")
        tokens = int(capacity[1].replace(",", ""))
        context = runtime.get("max_model_len", args.get("max_model_len", 0))
        if tokens < context:
            raise RuntimeError(f"Replica {index} has insufficient KV capacity for the configured context.")
        profiles.append({"replica": index, "args": args, "runtime": runtime, "kv_capacity_tokens": tokens,
                         "kernel_lines": [line for line in log.splitlines() if INT8_KERNEL in line
                                          or ("Using " in line and ("backend" in line or "Kernel" in line))]})
    return profiles


def write_serving_env(path, ready):
    fields = {
        "MODEL_DIR": "model", "VLLM_DTYPE": "dtype", "QUANT": "quantization",
        "TENSOR_PARALLEL_SIZE": "tensor_parallel_size", "MAX_MODEL_LEN": "max_model_len",
        "MAX_NUM_SEQS": "max_num_seqs", "MAX_NUM_BATCHED_TOKENS": "max_num_batched_tokens",
        "MAX_NUM_SCHEDULED_TOKENS": "max_num_scheduled_tokens", "GPU_MEM_UTIL": "gpu_memory_utilization",
        "ENABLE_PREFIX_CACHING": "enable_prefix_caching", "ATTENTION_BACKEND": "attention_backend",
        "TP_ALL_REDUCE_BACKENDS": "tp_all_reduce_backends", "NGRAM_TOKENS": "num_speculative_tokens",
        "NGRAM_LOOKUP_MIN": "prompt_lookup_min", "NGRAM_LOOKUP_MAX": "prompt_lookup_max",
        "KV_CAPACITY_TOKENS": "kv_capacity_tokens",
    }
    lines = ["# Settings observed at serving startup. Unreported vLLM defaults are omitted."]
    profiles = ready["profiles"]
    values = {"REPLICA_COUNT": len(profiles)}
    if ready["router_policy"] is not None:
        values.update({key.upper(): ready[key] for key in ("router_policy", "router_adaptive", "router_estimator")})
    for profile in profiles:
        args = profile["args"]
        actual = {**args, **profile["runtime"], "kv_capacity_tokens": profile["kv_capacity_tokens"]}
        if (args.get("speculative_config") or {}).get("method") == "ngram":
            actual.update(args["speculative_config"])
        prefix = f"REPLICA_{profile['replica']}_" if len(profiles) > 1 else ""
        values.update({prefix + env: actual[field] for env, field in fields.items()
                       if field in actual and actual[field] is not None})
    for key, value in values.items():
        if isinstance(value, list):
            value = ",".join(value)
        elif isinstance(value, bool):
            value = str(value).lower()
        lines.append(f"{key}={quote(str(value))}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def check_headroom(gpus, minimum_mib, samples_path=None):
    totals = {row[0]: int(row[-2]) for row in gpus}
    peak = {row[0]: int(row[-1]) for row in gpus}
    if samples_path is not None:
        with samples_path.open(newline="", encoding="utf-8") as stream:
            seen = set()
            for sample in csv.DictReader(stream):
                index = sample["gpu_index"]
                if index in totals and sample["memory_used_mib"]:
                    peak[index] = max(peak[index], int(sample["memory_used_mib"]))
                    seen.add(index)
        if seen != set(totals):
            raise RuntimeError("GPU memory telemetry is missing for at least one card.")
    available = {index: total - peak[index] for index, total in totals.items()}
    if any(value < minimum_mib for value in available.values()):
        raise RuntimeError(f"GPU memory headroom below {minimum_mib} MiB: {available}.")
    return available


def rows_for_run(path, official):
    if not (path / "run.json").is_file():
        return []
    stats, error = official["run_stats"](path / "run.json")
    run = json.loads((path / "run.json").read_text())
    timing = json.loads((path / "scenario_timing.json").read_text())
    events = path.parents[1] / "launch/router_events.jsonl"
    dispatches = [json.loads(line) for line in events.read_text().splitlines()] if events.is_file() else []
    quality = path / "quality.json"
    quality_acc = json.loads(quality.read_text())["acc"] if quality.exists() else None
    with (path / "gpu_util.csv").open(newline="", encoding="utf-8") as stream:
        samples = list(csv.DictReader(stream))
    score = (path / "score.log").read_text().splitlines() if (path / "score.log").exists() else []
    overall = next((line for line in score if line.startswith("SCORE:")), None) if path.name == "full" else None
    rows = []
    for sc, values in stats.items():
        start, end = (timing[sc][key] for key in ("start_ts", "end_ts"))
        routing = [item for item in dispatches if start <= item.get("dispatch_ts", 0) < end]
        gpu = {}
        for index in ("0", "1"):
            readings = [item for item in samples if item["gpu_index"] == index
                        and start <= float(item["timestamp_unix"]) < min(end, start + values["window_s"])]
            utilization = [int(item["utilization_gpu_pct"]) for item in readings if item["utilization_gpu_pct"]]
            memory = [int(item["memory_used_mib"]) for item in readings if item["memory_used_mib"]]
            gpu[index] = {"utilization_pct": sum(utilization) / len(utilization) if utilization else None,
                          "peak_memory_mib": max(memory, default=None), "samples": len(utilization)}
        rows.append({"scenario": sc, **values, "error_fraction_run": error,
                     "timeouts": sum(item["status"] == "timeout" for item in run["records"][sc]),
                     "retries": sum(item["retries"] for item in run["records"][sc]),
                     "replica_attempts": dict(Counter(item["backend"] for item in routing)),
                     "routing_reasons": dict(Counter(item["reason"] for item in routing)),
                     "router_rejected": sum(item["status"] == 429 for item in dispatches
                                            if "backend" not in item and start <= item["start_ts"] < end),
                     "quality_acc": quality_acc, "gpu": gpu,
                     "published_baseline_score": overall})
    return rows


def write_comparison(path, rows):
    fields = ["experiment", "scenario", "goodput_per_min", "ttft_p50", "ttft_p95", "tpot_p50", "tpot_p95",
              "e2e_p50", "errors", "timeouts", "quality_acc", "published_baseline_score"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def archive(output):
    destination = output.parent / (output.name + ".zip")
    with zipfile.ZipFile(destination, "x", compression=zipfile.ZIP_DEFLATED) as zipped:
        for path in sorted(output.rglob("*")):
            if path.name in ARTIFACTS and path.is_file() and not path.is_symlink():
                contents = path.read_bytes()
                zipped.writestr(path.relative_to(output).as_posix(), SECRET.sub(b"[REDACTED]", contents))
    with zipfile.ZipFile(destination) as zipped:
        invalid = zipped.testzip()
        if invalid:
            raise RuntimeError(f"Failed ZIP integrity check for {invalid}")
    digest = hashlib.sha256(destination.read_bytes()).hexdigest()
    destination.with_suffix(".zip.sha256").write_text(f"{digest}  {destination.name}\n", encoding="ascii")
    print(f"Archive {destination} | {destination.stat().st_size:,} bytes | SHA-256 {digest}", flush=True)
    return destination


def experiment(name, output, scratch, scenario=None, full=False, quality_only=False,
               reference_dependencies=False, cold_compile=False, history=None, h8_control=False):
    config = config_for(name)
    original_fp16 = config.get("architecture") == "organizer_fp16_tp2"
    fp16_ngram = config.get("architecture") == "fp16_tp2_ngram"
    baseline_limits = original_fp16 or fp16_ngram
    direct = baseline_limits or config.get("tensor_parallel_size") == 2
    engine_urls = (ROUTER,) if direct else BACKENDS
    router_url = None if direct else ROUTER
    if scenario is not None and scenario not in config["scenarios"]:
        raise ValueError(f"{name} does not cover {scenario}")
    if h8_control and (name != "H7.3" or quality_only or (not full and scenario is None)):
        raise ValueError("--h8-control requires H7.3 with an explicit screen or full run.")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if name.startswith("H7.") and not quality_only and not h8_control:
        if history is None or not history.is_file() or quality_passes(source_rows(history), name, commit) < 2:
            raise ValueError("H7 requires two complete Quality-only runs of at least 222/300 on this profile and commit.")
        if not full and scenario is None:
            raise ValueError("Select one scenario or full validation for H7.")
    if name.startswith("H8.") and not quality_only:
        if full and (history is None or not history.is_file() or quality_passes(source_rows(history), name, commit) < 1):
            raise ValueError("Run a complete H8 Quality-only attempt of at least 222/300 on this profile and commit first.")
        if not full and scenario is None:
            raise ValueError("Select one scenario or full validation for H8.")
    scenarios = [] if quality_only else [FULL] if full else [scenario] if scenario else config["scenarios"]
    mode = "quality-only" if quality_only else "full" if full else "screening"
    output.mkdir(parents=True)
    scratch.mkdir(parents=True, exist_ok=True)
    launch = output / "launch"
    launch.mkdir()
    failure = None
    server = None
    started = None
    bootstrap_started = None
    launch_status = None
    seconds_to_health = None
    total_seconds_to_health = None
    rows = []
    quality_summary = None
    try:
        write_json(output / "organizer_sha256.json", verify_organizers())
        (output / "git_commit.txt").write_text(commit + "\n", encoding="ascii")
        initial = gpu_state()
        write_json(output / "environment.json", {"python": sys.version, "gpus": initial,
                                                  "cpu_affinity": sorted(os.sched_getaffinity(0))})
        if (len(initial) != 2 or any("T4" not in row[2] or row[3] != "7.5"
                                    or int(row[4].split(".")[0]) < 580 or int(row[5]) < 15360
                                    for row in initial)):
            raise RuntimeError("Select two Tesla T4 GPUs with the CUDA 13 compatible driver.")
        if not ports_free() or not gpu_idle():
            raise RuntimeError("Service ports and both GPUs must be idle before starting.")
        minimum_space = 22 if baseline_limits else 15
        if disk_usage(scratch).free < minimum_space * 1024**3:
            raise RuntimeError(f"The scratch volume needs at least {minimum_space} GiB free for weights and packages.")
        requested = {"experiment": name, **config, "mode": mode, "selected_scenarios": scenarios,
                     "cold_compile": cold_compile}
        if fp16_ngram:
            requested["startup_budget_seconds"] = STARTUP_LIMIT_SECONDS
        if h8_control:
            requested["h8_control"] = True
        if fp16_ngram or config.get("w8a8_mode"):
            requested.update(model_repository=FP16_REPO, model_revision=FP16_REVISION)
        elif not original_fp16:
            checkpoint_repo, checkpoint_rev = PUBLIC_CHECKPOINTS[config.get("quantization", "awq")]
            requested.update(model_repository=checkpoint_repo, model_revision=checkpoint_rev)
        if reference_dependencies:
            requested["dependency_constraints_sha256"] = hashlib.sha256(REFERENCE_CONSTRAINTS.read_bytes()).hexdigest()
        write_json(output / "requested_config.json", requested)
        keys = set(re.findall(r"(?m)^([A-Z_][A-Z_0-9]*)=", (ROOT / "configs/default.env").read_text()))
        env = {key: value for key, value in os.environ.items()
               if key not in keys | {"CONFIG_FILE", "PYTHON_BIN", "PYTHONPATH", "PYTHONHOME", "BASE_URL",
                                     "BACKENDS", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "VLLM_API_KEY", "PIP_CONSTRAINT",
                                     "W8A8_MODE", "FP16_TP2_BASELINE_ARGS", "SERVING_ENV_FILE",
                                     "INSTALL_BENCHMARK_DEPS", "CHECKPOINT_PYTHON_BIN", "STARTUP_BUDGET_SECONDS",
                                     *FP16_TP2_OVERRIDES.values()}
               and not key.startswith("ROUTER_")}
        env.update(HF_HOME=str(scratch / "hf-cache"), HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                   PIP_CACHE_DIR=str(scratch / "pip-cache"), XDG_CACHE_HOME=str(scratch / "cache"),
                   VLLM_LOGGING_LEVEL="INFO",
                   VLLM_CACHE_ROOT=str(scratch / "vllm-cache"), CUDA_DEVICE_ORDER="PCI_BUS_ID")
        if cold_compile:
            cache = scratch / "cold-compile" / output.name
            env.update(VLLM_CACHE_ROOT=str(cache), TORCHINDUCTOR_CACHE_DIR=str(cache / "torchinductor"),
                       TRITON_CACHE_DIR=str(cache / "triton"))
        bootstrap_started = time.monotonic()

        def run_bootstrap(command, log, bootstrap_env, timeout):
            limit = min(timeout, startup_remaining(bootstrap_started)) if fp16_ngram else timeout
            run_logged(command, log, bootstrap_env, limit)

        python = ensure_venv(scratch / "venv", output, env, run_bootstrap)
        if reference_dependencies:
            env["PIP_CONSTRAINT"] = str(REFERENCE_CONSTRAINTS)
        env.update(PATH=str(python.parent) + os.pathsep + env["PATH"], PYTHON_BIN=str(python),
                   START_FOREGROUND="1", START_LOG_DIR=str(launch), ROUTER_EVENT_LOG=str(launch / "router_events.jsonl"),
                   GPU_DEVICES=",".join(row[1] for row in initial), WHEELS_DIR="")
        if not baseline_limits:
            env.update(MAX_NUM_SEQS=str(config["max_num_seqs"]), MAX_NUM_BATCHED_TOKENS=str(config["max_num_batched_tokens"]))
        if direct:
            env.update(REPLICA_COUNT="1")
        if fp16_ngram:
            env.update(QUANT="none", TENSOR_PARALLEL_SIZE="2", FP16_TP2_BASELINE_ARGS="1",
                       HF_HUB_CACHE=str(scratch / "hf-cache" / "hub"))
            if find_spec("huggingface_hub") is not None:
                env["CHECKPOINT_PYTHON_BIN"] = sys.executable
            env.update({variable: str(config[field]) for field, variable in FP16_TP2_OVERRIDES.items() if field in config})
        if config.get("disable_prefix_caching"):
            env["ENABLE_PREFIX_CACHING"] = "false"
        env.update({variable: str(config[field]) for field, variable in EXPERIMENT_ENV.items() if field in config})
        if original_fp16:
            run_logged([python, "-m", "pip", "install", "wrapt", "pyarrow"], output / "dependencies.log", env, 240)
        else:
            env["INSTALL_BENCHMARK_DEPS"] = "1"
        if fp16_ngram:
            env["STARTUP_BUDGET_SECONDS"] = str(int(startup_remaining(bootstrap_started)))
        started = time.monotonic()
        if original_fp16:
            model = str(scratch.resolve() / "fp16-models" / "Qwen3-8B")
            if not re.fullmatch(r"/[A-Za-z0-9_./-]+", model):
                raise ValueError("Use a simple absolute scratch path for the organizer launcher.")
            env.update(MODEL_DIR=model, PORT=str(PORTS[0]), CUDA_VISIBLE_DEVICES=env["GPU_DEVICES"],
                       QUANT="none", TENSOR_PARALLEL_SIZE="2")
            server = spawn(["bash", "organizers/serve_baseline.sh"], launch / "replica_0.log", env)
        else:
            server = spawn(["bash", "scripts/start.sh"], launch / "startup.log", env)
        health_timeout = startup_remaining(bootstrap_started) if fp16_ngram else 1200 if original_fp16 else 900
        wait_for(lambda: get(ROUTER + "/health") is not None, server, health_timeout, "Startup health deadline expired")
        reached_health = time.monotonic()
        seconds_to_health = reached_health - started
        total_seconds_to_health = reached_health - bootstrap_started
        ready = gpu_state()
        router = json.loads(get(router_url + "/stats")) if router_url else {}
        policy = router.get("policy")
        adaptive = router.get("adaptive", {}).get("enabled", False)
        if router_url and "router_policy" in config and policy != config["router_policy"]:
            raise RuntimeError("Router did not apply the requested experimental policy.")
        if adaptive != bool(config.get("router_adaptive", 0)):
            raise RuntimeError("Router did not apply the requested adaptive scheduling setting.")
        estimator = router.get("estimator", "legacy")
        if estimator != config.get("router_estimator", "legacy"):
            raise RuntimeError("Router did not apply the requested workload estimator.")
        launch_status = {"seconds_to_health": seconds_to_health, "total_seconds_to_health": total_seconds_to_health,
                         "gpus": ready,
                         "router_policy": policy, "router_adaptive": adaptive,
                         "router_estimator": estimator if router_url else None,
                         "profiles": profiled_launch(launch, config)}
        write_json(launch / "ready.json", launch_status)
        serving_env = launch / "active.env"
        write_serving_env(serving_env, launch_status)
        require_sampled_headroom = "gpu_mem_util" in config or name.startswith(("H4.", "H5.", "H6.", "H7.", "H8."))
        minimum_mib = 768 if require_sampled_headroom else 512
        check_headroom(ready, minimum_mib)
        run_logged([python, "-m", "pip", "freeze"], output / "installed_packages.log", env, 30)
        run_logged([python, "-m", "pip", "check"], output / "dependency_check.log", env, 30)
        selected = run_path(str(ROOT / "organizers/score.py"))
        for case in [FULL] if quality_only else scenarios:
            wait_for(lambda: drained(engine_urls, router_url), server, 45, "Queues did not drain before benchmarking.")
            group = "quality" if quality_only else "full" if full else case
            metrics = output / "metrics" / group
            metrics.mkdir(parents=True)
            stop = Event()
            speculative = config.get("ngram_tokens", 0)
            command = ["bash", "scripts/run_all.sh", group]
            if quality_only:
                command.append("--quality-only")
            with ThreadPoolExecutor(max_workers=1) as worker:
                collector = worker.submit(capture, metrics, engine_urls, router_url, stop, final_sample=bool(speculative))
                try:
                    run_logged(command, metrics / "benchmark_driver.log",
                               {**env, "BASE_URL": ROUTER, "RESULTS_DIR": str(output / "benchmark"),
                                "SERVING_ENV_FILE": str(serving_env), "SCENARIOS": case,
                                "RUN_QUALITY": "1" if full or quality_only else "0"},
                               5000 if full or quality_only else 2200, server)
                    wait_for(lambda: drained(engine_urls, router_url), server, 45, "Queues did not drain after benchmarking.")
                finally:
                    stop.set()
                    collector.result()
            benchmark = output / "benchmark" / group
            observed = rows_for_run(benchmark, selected)
            if speculative and observed:
                timing = json.loads((benchmark / "scenario_timing.json").read_text())
                spec = speculative_by_scenario(metrics / "replica_metrics.jsonl", timing, speculative, len(engine_urls))
                for row in observed:
                    row["speculative"] = spec[row["scenario"]]
            rows.extend({"experiment": name, **row} for row in observed)
            if full or quality_only:
                quality = json.loads((benchmark / "quality.json").read_text())
                quality_summary = {key: quality[key] for key in ("acc", "n", "split", "by_source")}
            if require_sampled_headroom:
                check_headroom(ready, minimum_mib, benchmark / "gpu_util.csv")
        verify_organizers()
    except BaseException as exc:
        failure = exc
    finally:
        if server is not None:
            try:
                stop_process(server)
                wait_for(lambda: ports_free() and gpu_idle(), None, 45, "GPU processes or service ports remain active.")
                write_json(output / "cleanup.json", {"gpus": gpu_state(), "ports_free": True, "gpu_idle": True})
            except Exception as exc:
                write_json(output / "cleanup.json", {"error": str(exc)})
                if failure is None:
                    failure = exc
        summary = {"experiment": name, "attempt": output.name, "mode": mode,
                   "status": "failed" if failure is not None else "complete",
                   "quality": quality_summary, "rows": rows}
        if seconds_to_health is not None:
            summary["seconds_to_health"] = seconds_to_health
            summary["total_seconds_to_health"] = total_seconds_to_health
        if launch_status is not None:
            summary["kv_capacity_tokens"] = [profile["kv_capacity_tokens"] for profile in launch_status["profiles"]]
        if failure is not None:
            summary["error"] = str(failure)
        write_json(output / "diagnostic_summary.json", summary)
        write_comparison(output / "experiment_comparison.csv", rows)
        report = [f"# {name} {summary['mode']}", "", f"Status **{summary['status']}**.", ""]
        if failure is not None:
            report.append(str(failure))
        if seconds_to_health is not None:
            report.append(f"- Launcher to health {seconds_to_health:.1f} s. "
                          f"Environment bootstrap through health {total_seconds_to_health:.1f} s.")
        if launch_status is not None:
            report.append(f"- KV capacity by engine {summary['kv_capacity_tokens']} tokens.")
        for row in rows:
            report.append(f"- {row['scenario']} goodput {row['goodput_per_min']:.2f}/min, "
                          f"TTFT p95 {row['ttft_p95']} s, E2E p50 {row['e2e_p50']} s, "
                          f"errors {row['errors']}, timeouts {row['timeouts']}, "
                          f"GPU utilization {[gpu['utilization_pct'] for gpu in row['gpu'].values()]}.")
            for engine in row.get("speculative", ()):
                acceptance = engine.get("acceptance_rate")
                rate = "unavailable" if acceptance is None else f"{acceptance:.2%}"
                report.append(f"  - Engine {engine['replica']} acceptance {rate} ({engine['status']}). "
                              f"Preemptions {engine.get('preemptions', 'unavailable')} "
                              f"({engine['preemption_status']}).")
        if quality_summary is not None:
            report.append(f"Public Quality {quality_summary['acc']:.2%} across {quality_summary['n']} items.")
        if full and rows:
            report.append(str(rows[0]["published_baseline_score"]))
        if not full:
            report.append("Diagnostic only. A comparable score requires Quality and all four scenarios.")
        (output / "diagnostic_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
        print("\n".join(report), flush=True)
        archive(output)
        if history is not None:
            update_history(history, [output])
    if failure is not None:
        raise failure


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=sorted(path.stem for path in (ROOT / "configs/experiments").glob("H[2345678].*.json")))
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--scenario", choices=SCENARIOS)
    selection.add_argument("--full", action="store_true")
    selection.add_argument("--quality-only", action="store_true")
    parser.add_argument("--output-root", type=Path, default=Path("/kaggle/working/h2_diagnostics"))
    parser.add_argument("--scratch", type=Path, default=Path("/tmp/qwen-h2"))
    parser.add_argument("--reference-dependencies", action="store_true", help="Use the archived H4.7 dependency constraints.")
    parser.add_argument("--cold-compile", action="store_true", help="Isolate compiler caches for this attempt.")
    parser.add_argument("--history", type=Path, help="Merge the attempt into a persistent comparison CSV.")
    parser.add_argument("--h8-control", action="store_true", help="Run the verified H7.3 reference for a matched H8 comparison.")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    experiment(args.experiment, args.output_root / f"{args.experiment}-{tag}", args.scratch,
               args.scenario, args.full, args.quality_only, args.reference_dependencies, args.cold_compile,
               args.history, args.h8_control)


if __name__ == "__main__":
    main()
