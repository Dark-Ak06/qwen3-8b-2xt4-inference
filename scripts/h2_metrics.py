import json
import math
import re
from time import time
from urllib.request import ProxyHandler, build_opener


HTTP = build_opener(ProxyHandler({}))
METRICS = {
    "num_requests_running", "num_requests_waiting", "num_requests_waiting_by_reason",
    "kv_cache_usage_perc", "prefix_cache_hits", "prefix_cache_queries", "num_preemptions",
    "prompt_tokens_by_source", "prompt_tokens", "generation_tokens", "request_success",
    "request_queue_time_seconds", "request_prefill_time_seconds", "request_decode_time_seconds",
    "request_prefill_kv_computed_tokens", "request_num_preemptions", "time_to_first_token_seconds",
    "request_time_per_output_token_seconds", "e2e_request_latency_seconds",
    "request_prompt_tokens", "request_generation_tokens", "prompt_tokens_cached",
    "spec_decode_num_drafts", "spec_decode_num_draft_tokens", "spec_decode_num_accepted_tokens",
    "spec_decode_num_accepted_tokens_per_pos",
}
LINE = re.compile(r"^vllm:([a-z_0-9]+)(\{.*?\})?\s+(\S+)")
SPEC_COUNTS = {
    "vllm:spec_decode_num_drafts_total": "drafts",
    "vllm:spec_decode_num_draft_tokens_total": "drafted_tokens",
    "vllm:spec_decode_num_accepted_tokens_total": "accepted_tokens",
}
SPEC_POSITION = "vllm:spec_decode_num_accepted_tokens_per_pos_total"
POSITION = re.compile(r'\bposition="(\d+)"')


def selected_gauges(raw):
    for line in raw.splitlines():
        match = LINE.match(line)
        if match:
            name, labels, value = match.groups()
            base = re.sub(r"_(total|bucket|sum|count)$", "", name)
            if (name in METRICS or base in METRICS) and math.isfinite(number := float(value)):
                yield {"name": f"vllm:{name}", "labels": labels or "", "value": number}


def get(url):
    with HTTP.open(url, timeout=2) as response:
        return response.read().decode()


def capture(output, backends, router, stop, interval=5, final_sample=False):
    with (output / "prometheus_raw.jsonl").open("x", encoding="utf-8") as raw_file, \
         (output / "replica_metrics.jsonl").open("x", encoding="utf-8") as structured, \
         (output / "router_metrics.jsonl").open("x", encoding="utf-8") as routing:
        while final_sample or not stop.is_set():
            final = stop.is_set()
            begin = time()
            for index, endpoint in enumerate(backends):
                sample = {"timestamp_unix": time(), "replica": index}
                try:
                    raw = get(endpoint + "/metrics")
                    raw_file.write(json.dumps({**sample, "text": raw}) + "\n")
                    sample["metrics"] = list(selected_gauges(raw))
                except (OSError, ValueError) as exc:
                    sample["error"] = type(exc).__name__
                structured.write(json.dumps(sample) + "\n")
            if router:
                sample = {"timestamp_unix": time()}
                try:
                    sample["stats"] = json.loads(get(router + "/stats"))
                except (OSError, ValueError) as exc:
                    sample["error"] = type(exc).__name__
                routing.write(json.dumps(sample) + "\n")
            for stream in (raw_file, structured, routing):
                stream.flush()
            if final:
                break
            stop.wait(max(0, interval - (time() - begin)))


def spec_snapshot(sample, width):
    counts = {}
    positions = [0] * width
    for item in sample["metrics"]:
        metric = item["name"]
        if metric in SPEC_COUNTS:
            key = SPEC_COUNTS[metric]
            counts[key] = counts.get(key, 0) + int(item["value"])
        elif metric == SPEC_POSITION:
            match = POSITION.search(item["labels"])
            if match and (index := int(match[1])) < width:
                positions[index] += int(item["value"])
    if len(counts) != len(SPEC_COUNTS):
        return None
    return counts, positions


def counter_bounds(snapshots, start, end, next_start):
    before = next((item for item in reversed(snapshots) if item[0] <= start), None)
    after = next((item for item in snapshots if end <= item[0] < next_start), None)
    if after is None:
        after = next((item for item in reversed(snapshots) if start < item[0] < min(end, next_start)), None)
    return before, after


def speculative_by_scenario(path, timing, width, engine_count=2):
    samples = {index: [] for index in range(engine_count)}
    preemptions = {index: [] for index in range(engine_count)}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            sample = json.loads(line)
            if "metrics" in sample:
                replica = sample["replica"]
                timestamp = sample["timestamp_unix"]
                snapshot = spec_snapshot(sample, width)
                if snapshot is not None:
                    samples[replica].append((timestamp, *snapshot))
                counts = [int(item["value"]) for item in sample["metrics"]
                          if item["name"] == "vllm:num_preemptions_total"]
                if counts:
                    preemptions[replica].append((timestamp, sum(counts)))
    windows = sorted(timing.items(), key=lambda item: item[1]["start_ts"])
    report = {}
    for i, (scenario, window) in enumerate(windows):
        start, end = window["start_ts"], window["end_ts"]
        next_start = windows[i + 1][1]["start_ts"] if i + 1 < len(windows) else math.inf
        report[scenario] = []
        for replica, snapshots in samples.items():
            record = {"replica": replica, "preemption_status": "missing bounds"}
            left, right = counter_bounds(preemptions[replica], start, end, next_start)
            if left is not None and right is not None:
                count = right[1] - left[1]
                if count < 0:
                    record["preemption_status"] = "counter reset"
                else:
                    record["preemptions"] = count
                    record["preemption_status"] = "bracketed" if right[0] >= end else "partial tail"
            report[scenario].append(record)
            before, after = counter_bounds(snapshots, start, end, next_start)
            if before is None or after is None:
                record["status"] = "missing bounds"
                continue
            delta = {key: value - before[1][key] for key, value in after[1].items()}
            by_position = [right - left for left, right in zip(before[2], after[2])]
            if min(*delta.values(), *by_position) < 0:
                record["status"] = "counter reset"
                continue
            drafts, offered, accepted = (delta[key] for key in ("drafts", "drafted_tokens", "accepted_tokens"))
            record.update({
                "status": "bracketed" if after[0] >= end else "partial tail",
                "sample_start_ts": before[0], "sample_end_ts": after[0], **delta,
                "acceptance_rate": accepted / offered if offered else None,
                "accepted_per_draft_including_target": 1 + accepted / drafts if drafts else None,
                "accepted_by_position": by_position,
                "accepted_per_draft_by_position": [count / drafts for count in by_position] if drafts else None,
            })
    return report
