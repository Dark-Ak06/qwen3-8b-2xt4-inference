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


def capture(output, backends, router, stop, interval=5):
    with (output / "prometheus_raw.jsonl").open("x", encoding="utf-8") as raw_file, \
         (output / "replica_metrics.jsonl").open("x", encoding="utf-8") as structured, \
         (output / "router_metrics.jsonl").open("x", encoding="utf-8") as routing:
        while not stop.is_set():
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
            sample = {"timestamp_unix": time()}
            try:
                sample["stats"] = json.loads(get(router + "/stats"))
            except (OSError, ValueError) as exc:
                sample["error"] = type(exc).__name__
            routing.write(json.dumps(sample) + "\n")
            for stream in (raw_file, structured, routing):
                stream.flush()
            stop.wait(max(0, interval - (time() - begin)))
