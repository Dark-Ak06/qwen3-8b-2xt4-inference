import argparse
import asyncio
from collections import OrderedDict, deque
from dataclasses import asdict, dataclass
from hashlib import blake2b
import json
import logging
import math
from operator import attrgetter
import os
import re
import time
from uuid import uuid4

from aiohttp import (
    ClientConnectorError, ClientError, ClientSession, ClientTimeout, DummyCookieJar, TCPConnector, web,
)
from yarl import URL


DEFAULT_BACKENDS = "http://127.0.0.1:8001,http://127.0.0.1:8002"
HOP_HEADERS = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "proxy-connection", "te", "trailer", "transfer-encoding", "upgrade",
}
HEALTH_TIMEOUT = ClientTimeout(total=1)
MAX_BODY_BYTES = 4 * 1024 * 1024
LOAD = attrgetter("in_flight")
POLICIES = {"requests", "tokens", "kv", "prefix", "hybrid"}
ESTIMATORS = {"legacy", "v2"}
CHAT_PATH = "/v1/chat/completions"
KV_INTERVAL = 1.0
KV_MAX_AGE = 3.0
KV_USAGE = re.compile(rb'^vllm:kv_cache_usage_perc(?:\{[^\n]*\})?[ \t]+(\S+)', re.MULTILINE)
KV_CAPACITY = re.compile(rb'^vllm:cache_config_info\{[^\n]*?\bkv_cache_size_tokens="(\d+)"', re.MULTILINE)
ENGINE_RUNNING = re.compile(rb'^vllm:num_requests_running(?:\{[^\n]*\})?[ \t]+(\S+)', re.MULTILINE)
ENGINE_WAITING = re.compile(rb'^vllm:num_requests_waiting(?:\{[^\n]*\})?[ \t]+(\S+)', re.MULTILINE)
ADAPTIVE_QUEUE_SIZE = 4
ADAPTIVE_WAIT = 0.150
PREFIX_TTL = 120
PREFIX_CACHE_ENTRIES = 2048
DATA_FRAME = b"\ndata:"


def first_token(buffer, data):
    buffer.extend(data)
    while (end := buffer.find(b"\n")) >= 0:
        line = bytes(buffer[:end])
        del buffer[:end + 1]
        if not line.startswith(b"data:"):
            continue
        try:
            event = json.loads(line[5:])
            if any(choice.get("text") or (choice.get("delta") or {}).get("content")
                   or (choice.get("delta") or {}).get("reasoning")
                   for choice in event.get("choices") or []):
                return True
        except (ValueError, AttributeError, TypeError, RecursionError):
            pass
    if len(buffer) > 256 * 1024:
        buffer.clear()
    return False


@dataclass(slots=True)
class Backend:
    url: str
    in_flight: int = 0
    requests: int = 0
    completed: int = 0
    errors: int = 0
    cancelled: int = 0


@dataclass(slots=True)
class RequestWork:
    prompt: int
    output: int
    prefixes: tuple[tuple[bytes, int], ...] = ()


class ReplicaLoad:
    def __init__(self, capacity):
        self.capacity = capacity
        self.prompt = self.output = self.generating = 0
        self.kv_usage = None
        self.kv_at = 0.0
        self.kv_reserved = 0
        self.kv_reservations = {}
        self.running = self.waiting = None
        self.admitted_tokens = 0
        self.retry_after = 0.0
        self.prefixes = OrderedDict()

    def workload(self, in_flight):
        return self.prompt + 4 * self.output + 16 * (self.generating + in_flight)

    def reserve_kv(self, tokens):
        lease = object()
        self.kv_reservations[lease] = (time.monotonic(), tokens)
        self.kv_reserved += tokens
        return lease

    def release_kv(self, lease):
        reservation = self.kv_reservations.pop(lease, None)
        if reservation is not None:
            self.kv_reserved -= reservation[1]

    def observe_kv(self, usage, capacity, started):
        self.kv_usage = usage
        self.capacity = capacity or self.capacity
        self.kv_at = time.monotonic()
        # Requests dispatched during the scrape may be missing from that snapshot.
        self.kv_reservations = {
            lease: reservation for lease, reservation in self.kv_reservations.items() if reservation[0] >= started
        }
        self.kv_reserved = sum(tokens for _, tokens in self.kv_reservations.values())

    def limits(self, hard_slots, now):
        fresh = (self.kv_usage is not None and now - self.kv_at <= KV_MAX_AGE
                 and self.running is not None and self.waiting is not None)
        if not fresh:
            return math.ceil(hard_slots * 0.75), int(self.capacity * 0.80) if self.capacity else None, False
        kv_pressure = max(0, self.kv_usage - 0.78)
        wait_pressure = min(1, self.waiting / hard_slots)
        slot_fraction = max(0.50, 1 - 2 * kv_pressure - 0.5 * wait_pressure)
        token_fraction = 0.95 - min(0.15, kv_pressure) - min(0.10, wait_pressure)
        return (math.ceil(hard_slots * slot_fraction),
                round(self.capacity * token_fraction) if self.capacity else None, True)

    def credit(self, work, now):
        for key, tokens in work.prefixes:
            if now - self.prefixes.get(key, -math.inf) <= PREFIX_TTL:
                return tokens
        return 0

    def remember(self, work, now):
        for key, _ in work.prefixes:
            self.prefixes[key] = now
            self.prefixes.move_to_end(key)
            if len(self.prefixes) > PREFIX_CACHE_ENTRIES:
                self.prefixes.popitem(last=False)


def text_tokens(value):
    if not isinstance(value, str):
        return 0
    divisor = 4 if value.isascii() else 2
    return (len(value) + divisor - 1) // divisor


def text_tokens_v2(value):
    if not isinstance(value, str) or not value:
        return 0
    size = len(value)
    if value.isascii():
        return (size + 3) // 4
    # Sample non-ASCII density in bounded time. A curly quote or accented name
    # should not double the cost assigned to an entire otherwise ASCII prompt.
    center = size // 2
    sample = value if size <= 4096 else value[:1024] + value[center - 1024:center + 1024] + value[-1024:]
    extra_bytes = len(sample.encode("utf-8", errors="surrogatepass")) - len(sample)
    return (size + 2 * extra_bytes * size // len(sample) + 3) // 4


def prefix_hints(payload, count_text=text_tokens):
    fields = ("model", "chat_template_kwargs", "chat_template_content_format",
              "add_generation_prompt", "continue_final_message", "cache_salt",
              "add_special_tokens", "lora_request")
    # Custom rendering can change the prefix, even for identical message content.
    if payload.get("truncate_prompt_tokens") is not None or payload.get("prompt_embeds") is not None:
        return ()
    if any(payload.get(field) for field in ("tools", "documents", "chat_template", "mm_processor_kwargs")):
        return ()
    options = json.dumps({field: payload[field] for field in fields if field in payload},
                         sort_keys=True, separators=(",", ":"))
    if len(options) > 4096:
        return ()
    digest = blake2b(options.encode(), digest_size=16)
    hints = []
    messages = payload.get("messages")
    if isinstance(messages, list):
        digest.update(b"chat")
        tokens = 0
        for message in messages[:4]:
            if not isinstance(message, dict):
                break
            role, content = message.get("role"), message.get("content")
            if role not in ("system", "developer", "user") or not isinstance(content, str):
                break
            sample = content[:4096]
            digest.update(json.dumps((role, message.get("name"), sample)).encode())
            tokens += count_text(sample)
            if tokens >= 64:
                hints.append((digest.digest(), tokens))
            if len(content) > len(sample) or role == "user":
                break
    elif isinstance(payload.get("prompt"), str):
        digest.update(b"text")
        sample = payload["prompt"][:4096]
        tokens = count_text(sample)
        if tokens >= 64:
            digest.update(sample.encode("utf-8", errors="surrogatepass"))
            hints.append((digest.digest(), tokens))
    return tuple(reversed(hints))


def parse_payload(body):
    try:
        payload = json.loads(body)
    except (ValueError, RecursionError):
        return None
    return payload if isinstance(payload, dict) else None


def estimate_work(body, context_len, use_prefix, *, estimator="legacy", path=None):
    return estimate_payload(parse_payload(body), len(body), context_len, use_prefix, estimator=estimator, path=path)


def legacy_token_counts(payload, body_size, context_len):
    messages = payload.get("messages")
    prompt = payload.get("prompt")
    prompts = 1
    if isinstance(messages, list):
        prompt_size = 8
        for message in messages[:256]:
            content = message.get("content") if isinstance(message, dict) else None
            prompt_size += 4 + text_tokens(content)
            if isinstance(content, list):
                prompt_size += sum(text_tokens(part.get("text")) for part in content[:256]
                                   if isinstance(part, dict))
        for field in ("tools", "documents", "chat_template"):
            if payload.get(field):
                prompt_size = max(prompt_size, body_size // 4)
                break
    elif isinstance(prompt, list) and prompt and type(prompt[0]) is not int:
        prompts = min(len(prompt), 256)
        prompt_size = sum(len(value) if isinstance(value, list) else text_tokens(value)
                          for value in prompt[:prompts])
    elif isinstance(prompt, list):
        prompt_size = len(prompt)
    else:
        prompt_size = text_tokens(prompt)
    prompt_size = min(context_len * prompts, max(1, prompt_size))
    budget = payload.get("max_completion_tokens")
    if type(budget) is not int:
        budget = payload.get("max_tokens")
    if type(budget) is not int:
        budget = 256
    choices = payload.get("n", 1)
    choices = min(128, max(1, choices)) if type(choices) is int else 1
    remaining = min(max(0, budget) * prompts, context_len * prompts - prompt_size) * choices
    return prompt_size, remaining


def chat_prompt_estimate(payload, body_size):
    messages = payload.get("messages")
    tokens = 0
    if isinstance(messages, list) and messages:
        sampled = messages[:256]
        for message in sampled:
            if not isinstance(message, dict):
                continue
            content = message.get("content")
            # Approximate role delimiters, newlines, and an optional name.
            tokens += 5 + text_tokens_v2(content) + text_tokens_v2(message.get("name"))
            if isinstance(content, list):
                tokens += sum(text_tokens_v2(part.get("text")) for part in content[:256]
                              if isinstance(part, dict))
        tokens = tokens * len(messages) // len(sampled)
    if payload.get("continue_final_message") is True:
        tokens = max(0, tokens - 2)
    elif payload.get("add_generation_prompt") is not False:
        tokens += 3
        options = payload.get("chat_template_kwargs")
        if isinstance(options, dict) and options.get("enable_thinking") is False:
            tokens += 4
    if payload.get("add_special_tokens") is True:
        tokens += 1
    if any(payload.get(field) for field in ("tools", "documents", "chat_template")):
        tokens = max(tokens, (body_size + 3) // 4)
    return tokens


def token_counts_v2(payload, body_size, context_len, path):
    chat = (path == CHAT_PATH) if path is not None else isinstance(payload.get("messages"), list)
    truncation = payload.get("truncate_prompt_tokens")
    prompt_limit = min(context_len, truncation) if type(truncation) is int and truncation >= 0 else context_len
    prompts = 1
    if chat:
        prompt_size = min(chat_prompt_estimate(payload, body_size), prompt_limit)
        budget = payload.get("max_completion_tokens")
        if type(budget) is not int:
            budget = payload.get("max_tokens")
    else:
        prompt = payload.get("prompt")
        batch = prompt if isinstance(prompt, list) and prompt and type(prompt[0]) is not int else [prompt]
        sampled = batch[:256]
        prompts = len(batch)
        prompt_size = sum(min(len(value) if isinstance(value, list) else text_tokens_v2(value), prompt_limit)
                          for value in sampled)
        prompt_size = prompt_size * prompts // len(sampled)
        # The pinned Completions endpoint only consumes max_tokens, defaulting to 16.
        budget = payload.get("max_tokens", 16)
    if type(budget) is not int:
        budget = 256
    choices = payload.get("n", 1)
    choices = min(128, max(1, choices)) if type(choices) is int else 1
    # Only bound by the absolute context limit. Prefill is an estimate and
    # must not cancel a real generation reservation when it reaches that limit.
    output = min(max(0, budget), context_len) * prompts * choices
    return max(1, prompt_size), output


def estimate_payload(payload, body_size, context_len, use_prefix, *, estimator="legacy", path=None):
    if payload is None:
        return None
    if estimator == "v2":
        prompt_size, remaining = token_counts_v2(payload, body_size, context_len, path)
        count_text = text_tokens_v2
    else:
        prompt_size, remaining = legacy_token_counts(payload, body_size, context_len)
        count_text = text_tokens
    try:
        hints = prefix_hints(payload, count_text) if use_prefix else ()
    except (ValueError, RecursionError):
        hints = ()
    return RequestWork(prompt_size, remaining, hints)


def metric_sample(data):
    match = KV_USAGE.search(data)
    try:
        usage = float(match[1]) if match else None
    except ValueError:
        return None, None
    capacity = KV_CAPACITY.search(data)
    if usage is None or not 0 <= usage <= 1:
        return None, None
    return usage, int(capacity[1]) if capacity else None


def engine_counts(data):
    values = []
    for pattern in (ENGINE_RUNNING, ENGINE_WAITING):
        match = pattern.search(data)
        try:
            value = float(match[1]) if match else None
        except ValueError:
            value = None
        values.append(int(value) if value is not None and math.isfinite(value) and value >= 0 else None)
    return tuple(values)


def frame_count(tail, data):
    boundary = len(DATA_FRAME) - 1
    count = (tail + data[:boundary]).count(DATA_FRAME) + data.count(DATA_FRAME)
    return count, (tail + data[-boundary:])[-boundary:]


def session_key(body: bytes) -> int | None:
    return payload_session_key(parse_payload(body))


def payload_session_key(payload) -> int | None:
    messages = payload.get("messages") if payload is not None else None
    if not isinstance(messages, list):
        return None

    first = {}
    for message in messages:
        role = message.get("role") if isinstance(message, dict) else None
        if role in ("system", "user") and role not in first:
            first[role] = message.get("content")
            if len(first) == 2:
                break
    if not first:
        return None

    prefix = json.dumps(first, sort_keys=True, separators=(",", ":"))
    return int.from_bytes(blake2b(prefix.encode(), digest_size=8).digest(), "big")


def forwarded_headers(headers, *, omit=()):
    blocked = HOP_HEADERS.union(omit)
    for value in headers.getall("Connection", ()):
        blocked.update(token.strip().lower() for token in value.split(","))
    return [(name, value) for name, value in headers.items() if name.lower() not in blocked]


def error_response(status: int, message: str, *, headers=None) -> web.Response:
    return web.json_response({"error": {"message": message}}, status=status, headers=headers)


class Router:
    def __init__(self):
        urls = [URL(value.strip().rstrip("/")) for value in os.getenv("BACKENDS", DEFAULT_BACKENDS).split(",")]
        if any(url.scheme not in ("http", "https") or not url.host or url.query or url.fragment for url in urls):
            raise ValueError("BACKENDS must contain comma-separated HTTP or HTTPS base URLs.")
        if len(set(urls)) != len(urls):
            raise ValueError("BACKENDS must contain distinct URLs.")
        self.backends = [Backend(str(url).rstrip("/")) for url in urls]
        self.margin = float(os.getenv("MARGIN", "1"))
        self.idle_threshold = int(os.getenv("IDLE_THRESHOLD", "1"))
        self.max_inflight = int(os.getenv("MAX_INFLIGHT", "64"))
        preferred = [int(value) for value in os.getenv("PREFERRED_IDLE", "0").replace(",", " ").split()]
        if any(not 0 <= index < len(self.backends) for index in preferred):
            raise ValueError("PREFERRED_IDLE must list zero-based BACKENDS indices.")
        if not math.isfinite(self.margin) or self.margin < 0 or self.idle_threshold < 0 or self.max_inflight < 0:
            raise ValueError("MARGIN, IDLE_THRESHOLD, and MAX_INFLIGHT must be nonnegative.")
        self.preferred_idle = [self.backends[index] for index in preferred]
        self.in_flight = 0
        self.rejected = 0
        self.event_path = os.getenv("ROUTER_EVENT_LOG")
        self.policy = os.getenv("ROUTER_POLICY", "requests")
        if self.policy not in POLICIES:
            raise ValueError(f"ROUTER_POLICY must be one of {', '.join(sorted(POLICIES))}.")
        self.estimator = os.getenv("ROUTER_ESTIMATOR", "legacy")
        if self.estimator not in ESTIMATORS:
            raise ValueError(f"ROUTER_ESTIMATOR must be one of {', '.join(sorted(ESTIMATORS))}.")
        adaptive = os.getenv("ROUTER_ADAPTIVE", "0")
        if adaptive not in ("0", "1"):
            raise ValueError("ROUTER_ADAPTIVE must be 0 or 1.")
        self.adaptive = adaptive == "1"
        if self.adaptive:
            self.hard_slots = int(os.getenv("MAX_NUM_SEQS", "16"))
            if self.hard_slots <= 0:
                raise ValueError("MAX_NUM_SEQS must be positive for adaptive scheduling.")
            self.admission_changed = asyncio.Event()
            self.admission_waiters = deque()
            self.admission_waited = self.admission_spilled = self.admission_rejected = 0
            self.admission_rerouted = self.admission_max_queued = self.admission_cancelled = 0
        self.decisions = self.decision_ns = self.decision_max_ns = 0
        self.decision_bounds_us = (10, 25, 50, 100, 250, 500, 1000)
        self.decision_bins = [0] * (len(self.decision_bounds_us) + 1)
        if self.policy != "requests" or self.adaptive:
            capacities = os.getenv("ROUTER_CAPACITY_TOKENS")
            fallback = [None] * len(self.backends)
            if capacities:
                fallback = [int(value) for value in capacities.split(",")]
                if len(fallback) != len(self.backends) or min(fallback) <= 0:
                    raise ValueError("ROUTER_CAPACITY_TOKENS must list a positive capacity per backend.")
            self.routing = {backend.url: ReplicaLoad(capacity) for backend, capacity in zip(self.backends, fallback)}
            self.context_len = int(os.getenv("MAX_MODEL_LEN", "8192"))
            if self.context_len <= 0:
                raise ValueError("MAX_MODEL_LEN must be positive for experimental routing.")

    def log_event(self, event):
        try:
            with open(self.event_path, "a", encoding="utf-8") as stream:
                stream.write(json.dumps(event) + "\n")
        except OSError:
            logging.exception("Could not write router diagnostic event")

    async def client_session(self, app: web.Application):
        timeout = ClientTimeout(total=None, connect=3)
        connector = TCPConnector(limit=self.max_inflight + len(self.backends))
        async with ClientSession(
            timeout=timeout,
            connector=connector,
            cookie_jar=DummyCookieJar(),
            auto_decompress=False,
            skip_auto_headers={"Accept-Encoding", "Content-Type"},
        ) as session:
            self.session = session
            poller = asyncio.create_task(self.poll_kv()) if self.policy == "kv" or self.adaptive else None
            try:
                yield
            finally:
                if poller is not None:
                    poller.cancel()
                    await asyncio.gather(poller, return_exceptions=True)

    async def sample_kv(self, backend):
        state = self.routing[backend.url]
        started = time.monotonic()
        try:
            async with self.session.get(backend.url + "/metrics", timeout=HEALTH_TIMEOUT,
                                        allow_redirects=False) as response:
                if response.status == 200:
                    data = await response.read()
                    usage, capacity = metric_sample(data)
                    if usage is not None:
                        state.observe_kv(usage, capacity, started)
                        if self.adaptive:
                            state.running, state.waiting = engine_counts(data)
                            self.wake_admission()
                        return
        except (ClientError, asyncio.TimeoutError, ValueError):
            pass
        state.kv_usage = None
        if self.adaptive:
            self.wake_admission()

    async def poll_kv(self):
        while True:
            await asyncio.gather(*(self.sample_kv(backend) for backend in self.backends))
            await asyncio.sleep(KV_INTERVAL)

    def select_backend(self, key: int | None) -> tuple[Backend, str]:
        active = sum(backend.in_flight for backend in self.backends)
        if active < self.idle_threshold and self.preferred_idle:
            return min(self.preferred_idle, key=LOAD), "idle_preference"
        if key is not None:
            sticky = self.backends[key % len(self.backends)]
            if sticky.in_flight <= active / len(self.backends) + self.margin:
                return sticky, "sticky_hit"
        return min(self.backends, key=LOAD), "least_loaded" if key is None else "sticky_capacity_fallback"

    def select_experimental(self, work, candidates):
        now = time.monotonic()
        usable = [item for item in candidates if self.routing[item.url].retry_after <= now]
        if not usable:
            usable = candidates
        pairs = [(item, self.routing[item.url]) for item in usable]
        known_capacity = all(state.capacity for _, state in pairs)
        kv_fresh = self.policy == "kv" and all(
            state.kv_usage is not None and now - state.kv_at <= KV_MAX_AGE for _, state in pairs
        )
        least_count = min(item.in_flight for item in usable)

        def rank(pair):
            backend, state = pair
            credit = state.credit(work, now) if self.policy in ("prefix", "hybrid") else 0
            capacity = state.capacity if known_capacity else 1
            workload = state.workload(backend.in_flight) / capacity
            tie = (backend.in_flight, backend not in self.preferred_idle)
            if kv_fresh:
                pressure = state.kv_usage
                if known_capacity:
                    pressure += (state.kv_reserved + work.prompt + work.output) / capacity
                return pressure, workload, tie
            if self.policy == "prefix":
                return -(credit if backend.in_flight <= least_count + self.margin else 0), tie
            return workload - 0.5 * credit / capacity, tie

        winner, state = min(pairs, key=rank)
        if self.policy == "kv":
            return winner, "kv_pressure" if kv_fresh else "kv_unavailable_tokens"
        if self.policy == "prefix":
            hit = winner.in_flight <= least_count + self.margin and state.credit(work, now)
            return winner, "recent_prefix" if hit else "prefix_least_loaded"
        return winner, "token_prefix_hybrid" if self.policy == "hybrid" else "least_token_work"

    def wake_admission(self):
        if self.admission_waiters:
            self.admission_changed.set()
            self.admission_changed = asyncio.Event()

    def admission_candidate(self, preferred, candidates, work, *, soft):
        now = time.monotonic()
        available = [item for item in candidates if item.in_flight < self.hard_slots]
        ready = [item for item in available if self.routing[item.url].retry_after <= now]
        ranked = []
        for backend in ready or available:
            state = self.routing[backend.url]
            slots, tokens, fresh = state.limits(self.hard_slots, now)
            engine_work = state.running + state.waiting if fresh else 0
            outstanding = max(backend.in_flight, engine_work)
            projected = state.admitted_tokens + work.prompt + work.output
            fits = outstanding < slots and (tokens is None or projected <= tokens)
            # An idle replica must be able to start one valid request, even if it exceeds a soft estimate.
            if soft and outstanding and not fits:
                continue
            if soft and backend is preferred:
                return backend
            pressure = max(outstanding / slots, projected / (tokens or math.inf))
            if fresh:
                pressure = max(pressure, state.kv_usage)
            workload = state.workload(backend.in_flight) / (state.capacity or 1)
            ranked.append(((pressure, workload, backend is not preferred), backend))
        return min(ranked, key=lambda item: item[0])[1] if ranked else None

    async def admit(self, preferred, work):
        queue = self.admission_waiters
        if not queue:
            candidate = self.admission_candidate(preferred, self.backends, work, soft=True)
            if candidate is not None:
                self.admission_rerouted += candidate is not preferred
                return candidate, "adaptive_alternate" if candidate is not preferred else None, 0

        queued_seconds = 0
        if len(queue) < ADAPTIVE_QUEUE_SIZE:
            ticket = object()
            queue.append(ticket)
            self.admission_waited += 1
            self.admission_max_queued = max(self.admission_max_queued, len(queue))
            begin = time.monotonic()
            try:
                while (remaining := ADAPTIVE_WAIT - (time.monotonic() - begin)) > 0:
                    if queue[0] is ticket:
                        candidate = self.admission_candidate(preferred, self.backends, work, soft=True)
                        if candidate is not None:
                            self.admission_rerouted += candidate is not preferred
                            return candidate, "adaptive_wait", time.monotonic() - begin
                    try:
                        await asyncio.wait_for(self.admission_changed.wait(), remaining)
                    except asyncio.TimeoutError:
                        break
                queued_seconds = time.monotonic() - begin
            except asyncio.CancelledError:
                self.admission_cancelled += 1
                raise
            finally:
                queue.remove(ticket)
                self.wake_admission()

        # The soft gate can delay work briefly. Under sustained pressure, use an
        # available hard slot instead of forcing a client to retry solely on estimates.
        candidate = self.admission_candidate(preferred, self.backends, work, soft=False)
        if candidate is not None:
            self.admission_spilled += 1
            self.admission_rerouted += candidate is not preferred
            return candidate, "adaptive_spill", queued_seconds
        self.admission_rejected += 1
        return None, "adaptive_hard_limit", queued_seconds

    def reject(self) -> web.Response:
        self.rejected += 1
        return error_response(429, "Too many in-flight requests", headers={"Retry-After": "1"})

    async def proxy(self, request: web.Request) -> web.StreamResponse:
        event = {"id": uuid4().hex, "start_ts": time.time(), "path": request.path} if self.event_path else None
        if self.in_flight >= self.max_inflight:
            if event is not None:
                self.log_event({**event, "status": 429, "reason": "admission_limit"})
            return self.reject()
        self.in_flight += 1
        try:
            body = await request.read() if request.method == "POST" else None
            adaptive_post = self.adaptive and request.method == "POST"
            timed = event is not None or self.policy != "requests" or adaptive_post
            started = time.perf_counter_ns() if timed else 0
            identity = request.headers.get("Content-Encoding", "identity").lower() == "identity"
            key = None
            work = None
            if body and identity and (self.policy != "requests" or adaptive_post):
                payload = parse_payload(body)
                work = estimate_payload(payload, len(body), self.context_len, self.policy in ("prefix", "hybrid"),
                                        estimator=self.estimator, path=request.path)
                if self.policy == "requests" and request.path == CHAT_PATH:
                    key = payload_session_key(payload)
            elif body and identity and request.path == CHAT_PATH:
                key = session_key(body)
            if work is not None and self.policy != "requests":
                first, reason = self.select_experimental(work, self.backends)
            else:
                first, reason = self.select_backend(key)
            if timed:
                elapsed = time.perf_counter_ns() - started
                self.decisions += 1
                self.decision_ns += elapsed
                self.decision_max_ns = max(self.decision_max_ns, elapsed)
                for index, bound in enumerate(self.decision_bounds_us):
                    if elapsed <= bound * 1000:
                        break
                else:
                    index = len(self.decision_bounds_us)
                self.decision_bins[index] += 1
            queue_seconds = 0
            if adaptive_post:
                if work is None:
                    work = RequestWork(self.context_len, 0)
                first, adjusted, queue_seconds = await self.admit(first, work)
                reason = adjusted or reason
            headers = forwarded_headers(request.headers, omit=("host", "content-length"))
            if event is not None:
                headers = [(name, value) for name, value in headers if name.lower() != "x-request-id"]
                headers.append(("X-Request-Id", event["id"]))
                event.update(upload_and_selection_s=max(0, time.time() - event["start_ts"] - queue_seconds),
                             router_queue_s=queue_seconds,
                             policy=self.policy, decision_us=elapsed / 1000)
                if work is not None:
                    event.update(estimated_prompt_tokens=work.prompt, estimated_output_budget=work.output)
                    if self.estimator == "v2":
                        event["estimator"] = self.estimator
            if first is None:
                if event is not None:
                    self.log_event({**event, "status": 429, "reason": reason})
                return self.reject()
            response = await self.forward(first, request, body, headers, event, reason, work)
            if response is not None:
                return response
            # A connector failure happens before the request is sent.
            remaining = [item for item in self.backends if item is not first]
            if self.policy == "requests" or work is None:
                remaining.sort(key=LOAD)
            while remaining:
                backend = (self.select_experimental(work, remaining)[0]
                           if work is not None and self.policy != "requests" else remaining[0])
                if adaptive_post:
                    backend = (self.admission_candidate(backend, remaining, work, soft=True)
                               or self.admission_candidate(backend, remaining, work, soft=False))
                    if backend is None:
                        break
                remaining.remove(backend)
                response = await self.forward(backend, request, body, headers, event, "connector_retry", work)
                if response is not None:
                    return response
            return error_response(502, "No inference backend reachable")
        finally:
            self.in_flight -= 1

    async def forward(self, backend, request, body, headers, event, reason, work=None) -> web.StreamResponse | None:
        backend.in_flight += 1
        backend.requests += 1
        state = self.routing[backend.url] if work is not None else None
        lease = None
        if state is not None:
            prompt, output = work.prompt, work.output
            state.prompt += prompt
            state.output += output
            if self.adaptive:
                state.admitted_tokens += prompt + output
            if self.policy == "kv":
                lease = state.reserve_kv(prompt + output)
        tail = None
        initial_frames = 0
        generating = False
        downstream = None
        attempt = None
        if event is not None:
            attempt = {**event, "backend": backend.url, "reason": reason, "dispatch_ts": time.time(),
                       "backend_in_flight": backend.in_flight}
        try:
            url = URL(backend.url + request.rel_url.raw_path_qs, encoded=True)
            async with self.session.request(
                request.method, url, data=body, headers=headers, allow_redirects=False
            ) as upstream:
                downstream = web.StreamResponse(
                    status=upstream.status,
                    headers=forwarded_headers(upstream.headers),
                )
                if attempt is not None:
                    attempt.update(status=upstream.status, headers_ts=time.time(),
                                   upstream_request_id=upstream.headers.get("X-Request-Id"))
                is_sse = upstream.content_type == "text/event-stream"
                if (state is not None and self.policy != "prefix" and is_sse and upstream.status < 400
                        and upstream.headers.get("Content-Encoding", "identity").lower() == "identity"):
                    tail = b"\n"
                buffer = bytearray() if attempt is not None and is_sse else None
                await downstream.prepare(request)
                async for data in upstream.content.iter_any():
                    if buffer is not None and first_token(buffer, data):
                        attempt["ttft_s"] = time.time() - attempt["start_ts"]
                        buffer = None
                    if tail is not None:
                        count, tail = frame_count(tail, data)
                        if not generating:
                            # The first OpenAI SSE frame can carry only the assistant role.
                            initial_frames += count
                            if initial_frames >= 2:
                                state.prompt -= prompt
                                prompt = 0
                                state.generating += 1
                                generating = True
                                count = initial_frames - 1
                        if generating:
                            used = min(output, count)
                            state.output -= used
                            output -= used
                            if not output:
                                tail = None
                    await downstream.write(data)
                await downstream.write_eof()
                if upstream.status >= 400:
                    backend.errors += 1
                else:
                    backend.completed += 1
                    if state is not None and work.prefixes and 200 <= upstream.status < 300:
                        state.remember(work, time.monotonic())
                return downstream
        except asyncio.CancelledError:
            backend.cancelled += 1
            if attempt is not None:
                attempt["outcome"] = "client_cancelled"
            raise
        except ClientConnectorError:
            backend.errors += 1
            if state is not None:
                state.retry_after = time.monotonic() + 1
                state.kv_usage = None
                state.prefixes.clear()
            if attempt is not None:
                attempt["outcome"] = "connect_failed"
            return None
        except (ClientError, OSError, asyncio.TimeoutError) as exc:
            if attempt is not None:
                attempt["outcome"] = type(exc).__name__
            transport = request.transport
            if transport is None or transport.is_closing():
                backend.cancelled += 1
                raise asyncio.CancelledError from exc
            backend.errors += 1
            if downstream is not None and downstream.prepared:
                transport.close()
                return downstream
            return error_response(502, "Inference backend request failed")
        finally:
            backend.in_flight -= 1
            if state is not None:
                state.prompt -= prompt
                state.output -= output
                state.generating -= generating
                if lease is not None:
                    state.release_kv(lease)
                if self.adaptive:
                    state.admitted_tokens -= work.prompt + work.output
            if self.adaptive:
                self.wake_admission()
            if attempt is not None:
                self.log_event({**attempt, "end_ts": time.time()})

    async def backend_healthy(self, backend: Backend) -> bool:
        try:
            async with self.session.get(
                backend.url + "/health", timeout=HEALTH_TIMEOUT, allow_redirects=False
            ) as response:
                return 200 <= response.status < 300
        except (ClientError, asyncio.TimeoutError):
            return False

    async def health(self, request: web.Request) -> web.Response:
        health = await asyncio.gather(*(self.backend_healthy(backend) for backend in self.backends))
        return web.Response(status=200 if all(health) else 503)

    async def stats(self, request: web.Request) -> web.Response:
        result = {
            "in_flight": self.in_flight,
            "rejected": self.rejected,
            "policy": self.policy,
            "estimator": self.estimator,
            "adaptive": {"enabled": self.adaptive},
            "backends": [asdict(backend) for backend in self.backends],
        }
        if self.adaptive:
            result["adaptive"].update(
                queued=len(self.admission_waiters), peak_queued=self.admission_max_queued,
                queue_limit=ADAPTIVE_QUEUE_SIZE, wait_limit_ms=int(ADAPTIVE_WAIT * 1000),
                waited=self.admission_waited, spilled=self.admission_spilled,
                rerouted=self.admission_rerouted, rejected=self.admission_rejected,
                cancelled=self.admission_cancelled,
            )
        if self.policy != "requests" or self.adaptive:
            now = time.monotonic()
            for backend in result["backends"]:
                state = self.routing[backend["url"]]
                backend.update(
                    estimated_work=state.workload(backend["in_flight"]), estimated_pending_prompt=state.prompt,
                    estimated_remaining_output=state.output, observed_generating=state.generating,
                    kv_usage=state.kv_usage if now - state.kv_at <= KV_MAX_AGE else None,
                    kv_capacity_tokens=state.capacity,
                )
                if self.adaptive:
                    slots, tokens, fresh = state.limits(self.hard_slots, now)
                    backend.update(hard_slots=self.hard_slots, soft_slots=slots, soft_token_budget=tokens,
                                   telemetry_fresh=fresh, engine_running=state.running if fresh else None,
                                   engine_waiting=state.waiting if fresh else None,
                                   estimated_admitted_tokens=state.admitted_tokens)
        if self.decisions:
            result["routing"] = {
                "decisions": self.decisions, "mean_decision_us": self.decision_ns / self.decisions / 1000,
                "max_decision_us": self.decision_max_ns / 1000, "decision_bounds_us": self.decision_bounds_us,
                "decision_bins": self.decision_bins,
            }
        return web.json_response(result)


def create_app() -> web.Application:
    router = Router()
    app = web.Application(
        client_max_size=MAX_BODY_BYTES,
        handler_args={"handler_cancellation": True, "auto_decompress": False},
    )
    app.cleanup_ctx.append(router.client_session)
    app.router.add_post(CHAT_PATH, router.proxy)
    app.router.add_post("/v1/completions", router.proxy)
    app.router.add_get("/v1/models", router.proxy, allow_head=False)
    app.router.add_get("/health", router.health)
    app.router.add_get("/stats", router.stats)
    return app


if __name__ == "__main__":
    import uvloop

    parser = argparse.ArgumentParser(description="Route OpenAI inference requests to vLLM replicas.")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    level = os.getenv("LOG_LEVEL", "WARNING").upper()
    try:
        logging.basicConfig(level=level)
        app = create_app()
    except ValueError as exc:
        parser.error(str(exc))
    web.run_app(
        app, host="127.0.0.1", port=args.port, loop=uvloop.new_event_loop(), print=None,
        access_log=logging.getLogger("aiohttp.access") if level == "DEBUG" else None,
    )
