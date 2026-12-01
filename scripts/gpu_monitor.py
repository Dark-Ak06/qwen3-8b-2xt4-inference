import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import re
import signal
from statistics import mean
import subprocess
import sys
import time


FIELDS = ("timestamp_unix", "gpu_index", "utilization_gpu_pct", "memory_used_mib")
FLAG_SCENARIOS = {"S1", "S2", "S4"}
SMI_QUERY = ("nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader,nounits")
SCENARIO_START = re.compile(rb"^== (S[0-9]+): window ")
SCENARIO_FINISH = re.compile(rb"^\s+(S[0-9]+): [0-9]+ requests, ")


def query_gpus() -> list[tuple[int, int | None, int | None]]:
    try:
        result = subprocess.run(SMI_QUERY, capture_output=True, text=True, check=True, timeout=3)
    except subprocess.CalledProcessError as exc:
        detail = exc.stderr.strip() or exc.stdout.strip() or f"status {exc.returncode}"
        raise RuntimeError(f"nvidia-smi failed: {detail}") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("nvidia-smi timed out") from exc

    readings = []
    def numeric(value):
        value = value.strip()
        return None if value in {"N/A", "[N/A]", "[Not Supported]"} else int(value)

    for index, utilization_pct, memory_mib in csv.reader(result.stdout.splitlines(), skipinitialspace=True):
        utilization = numeric(utilization_pct)
        if utilization is not None and not 0 <= utilization <= 100:
            raise ValueError(f"Invalid utilization for GPU {index}: {utilization}")
        readings.append((int(index), utilization, numeric(memory_mib)))
    if not readings:
        raise ValueError("nvidia-smi returned no GPUs")
    return readings


def sample(output: Path) -> None:
    stopping = False

    def stop(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    with output.open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        initialized = False
        next_sample = time.monotonic()
        while not stopping:
            try:
                readings = query_gpus()
            except (OSError, RuntimeError, ValueError) as exc:
                if not initialized:
                    raise
                print(f"GPU sample missed: {exc}", file=sys.stderr)
            else:
                timestamp = f"{time.time():.9f}"
                if not initialized:
                    writer.writerow(FIELDS)
                    initialized = True
                writer.writerows((timestamp, *reading) for reading in readings)
                file.flush()

            next_sample += 1
            now = time.monotonic()
            if next_sample <= now:
                next_sample = now + 1
            if not stopping:
                time.sleep(next_sample - now)


def epoch_seconds(value) -> float:
    if type(value) in (int, float):
        timestamp = float(value)
    elif isinstance(value, str):
        date = datetime.fromisoformat(value.removesuffix("Z") + "+00:00" if value.endswith("Z") else value)
        if date.utcoffset() is None:
            raise ValueError("ISO scenario timestamps must include a timezone")
        timestamp = date.timestamp()
    else:
        raise ValueError("Expected epoch seconds or an ISO timestamp")
    if not math.isfinite(timestamp):
        raise ValueError("Timestamps must be finite")
    return timestamp


def record_windows(output: Path, command: list[str]) -> int:
    timings = {}
    with output.open("x", encoding="utf-8") as file:
        with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
            for line in process.stdout:
                start = SCENARIO_START.match(line)
                finish = SCENARIO_FINISH.match(line)
                if start:
                    timings[start[1].decode("ascii")] = {"start_ts": time.time()}
                elif finish:
                    timing = timings.get(finish[1].decode("ascii"))
                    if timing is not None:
                        timing["end_ts"] = time.time()
                if start or finish:
                    file.seek(0)
                    json.dump(timings, file, indent=2)
                    file.write("\n")
                    file.truncate()
                    file.flush()
                sys.stdout.buffer.write(line)
                sys.stdout.buffer.flush()
    return process.returncode if process.returncode >= 0 else 128 - process.returncode


def observed_windows(durations: dict, scenario_timing: Path | None) -> list[tuple[str, float, float]]:
    if scenario_timing is None:
        raise ValueError("Organizer run.json needs --scenario-timing to locate its windows on the GPU timeline")
    with scenario_timing.open(encoding="utf-8") as file:
        timings = json.load(file)

    windows = []
    for scenario, duration in durations.items():
        timing = timings.get(scenario, {})
        if "start_ts" not in timing or "end_ts" not in timing:
            raise ValueError(f"Missing load generator start or finish marker for {scenario}")
        if type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0:
            raise ValueError(f"Invalid window duration for {scenario}: {duration}")
        start = epoch_seconds(timing["start_ts"])
        end = min(start + duration, epoch_seconds(timing["end_ts"]))
        if end <= start:
            raise ValueError(f"Invalid observed time window for {scenario}")
        windows.append((scenario, start, end))
    return windows


def scenario_windows(run_json: Path, scenario_timing: Path | None = None) -> list[tuple[str, float, float]]:
    with run_json.open(encoding="utf-8") as file:
        run = json.load(file)
    if "scenarios" not in run and "windows_s" in run:
        windows = observed_windows(run["windows_s"], scenario_timing)
        if not windows:
            raise ValueError("run.json contains no scenario windows")
        return sorted(windows, key=lambda window: window[1])

    scenarios = run["scenarios"]
    if isinstance(scenarios, list):
        entries = ((window.get("scenario", window.get("name")), window) for window in scenarios)
    elif isinstance(scenarios, dict):
        entries = scenarios.items()
    else:
        raise ValueError("run.json must contain a scenarios object or array")

    windows = []
    for scenario, window in entries:
        if not isinstance(scenario, str) or not scenario:
            raise ValueError("Each scenario window needs a name")
        try:
            start = epoch_seconds(window.get("start_ts", window.get("start_time")))
            end = epoch_seconds(window.get("end_ts", window.get("end_time")))
            if end <= start:
                raise ValueError("end must be later than start")
        except (AttributeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid time window for {scenario}: {exc}") from exc
        windows.append((scenario, start, end))
    if not windows:
        raise ValueError("run.json contains no scenario windows")
    return sorted(windows, key=lambda window: window[1])


def summarize(samples_csv: Path, run_json: Path, scenario_timing: Path | None = None) -> None:
    windows = scenario_windows(run_json, scenario_timing)
    by_gpu = {}
    with samples_csv.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            samples = by_gpu.setdefault(int(row["gpu_index"]), [])
            if row["utilization_gpu_pct"]:
                samples.append((float(row["timestamp_unix"]), int(row["utilization_gpu_pct"])))
    if not by_gpu:
        raise ValueError("The GPU utilization CSV contains no readings")

    print("Scenario\tGPU\tAverage utilization\tSamples\tStatus")
    for scenario, start, end in windows:
        for gpu, samples in sorted(by_gpu.items()):
            values = [utilization for timestamp, utilization in samples if start <= timestamp < end]
            if not values:
                print(f"{scenario}\t{gpu}\tN/A\t0\tNO SAMPLES")
                continue
            average = mean(values)
            status = "BELOW 50%" if scenario in FLAG_SCENARIOS and average < 50 else ""
            print(f"{scenario}\t{gpu}\t{average:.2f}%\t{len(values)}\t{status}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample GPU utilization and summarize it by benchmark scenario.")
    commands = parser.add_subparsers(dest="command", required=True)
    sampler = commands.add_parser("sample", help="Write a sample every second until interrupted.")
    sampler.add_argument("csv", type=Path)
    recorder = commands.add_parser("record-windows", help="Run loadgen and timestamp its scenario messages.")
    recorder.add_argument("output", type=Path)
    recorder.add_argument("loadgen_command", nargs=argparse.REMAINDER)
    summary = commands.add_parser("summarize", help="Report average utilization within the run.json windows.")
    summary.add_argument("csv", type=Path)
    summary.add_argument("run_json", type=Path)
    summary.add_argument("--scenario-timing", type=Path)
    args = parser.parse_args()

    try:
        if args.command == "sample":
            sample(args.csv)
        elif args.command == "record-windows":
            command = args.loadgen_command
            if command[:1] == ["--"]:
                command = command[1:]
            if not command:
                recorder.error("a loadgen command is required")
            raise SystemExit(record_windows(args.output, command))
        else:
            summarize(args.csv, args.run_json, args.scenario_timing)
    except (AttributeError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        parser.exit(1, f"GPU monitor: {exc}\n")


if __name__ == "__main__":
    main()
