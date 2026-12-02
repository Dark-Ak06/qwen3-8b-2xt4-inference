import argparse
import asyncio
from collections import OrderedDict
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
KV_INTERVAL = 1.0
KV_MAX_AGE = 3.0
KV_USAGE = re.compile(rb'^vllm:kv_cache_usage_perc(?:\{[^\n]*\})?[ \t]+(\S+)', re.MULTILINE)
KV_CAPACITY = re.compile(rb'^vllm:cache_config_info\{[^\n]*?\bkv_cache_size_tokens="(\d+)"', re.MULTILINE)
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


def prefix_hints(payload):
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
            tokens += text_tokens(sample)
            if tokens >= 64:
                hints.append((digest.digest(), tokens))
            if len(content) > len(sample) or role == "user":
                break
    elif isinstance(payload.get("prompt"), str):
        digest.update(b"text")
        sample = payload["prompt"][:4096]
        tokens = text_tokens(sample)
        if tokens >= 64:
            digest.update(sample.encode("utf-8", errors="surrogatepass"))
            hints.append((digest.digest(), tokens))
    return tuple(reversed(hints))


def estimate_work(body, context_len, use_prefix):
    try:
        payload = json.loads(body)
    except (ValueError, RecursionError):
        return None
    if not isinstance(payload, dict):
        return None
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
                prompt_size = max(prompt_size, len(body) // 4)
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
    try:
        hints = prefix_hints(payload) if use_prefix else ()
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


def frame_count(tail, data):
    boundary = len(DATA_FRAME) - 1
    count = (tail + data[:boundary]).count(DATA_FRAME) + data.count(DATA_FRAME)
    return count, (tail + data[-boundary:])[-boundary:]


def session_key(body: bytes) -> int | None:
    try:
        payload = json.loads(body)
    except (ValueError, RecursionError):
        return None
    messages = payload.get("messages") if isinstance(payload, dict) else None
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
        self.decisions = self.decision_ns = self.decision_max_ns = 0
        self.decision_bounds_us = (10, 25, 50, 100, 250, 500, 1000)
        self.decision_bins = [0] * (len(self.decision_bounds_us) + 1)
        if self.policy != "requests":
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
            poller = asyncio.create_task(self.poll_kv()) if self.policy == "kv" else None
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
                    usage, capacity = metric_sample(await response.read())
                    if usage is not None:
                        state.observe_kv(usage, capacity, started)
                        return
        except (ClientError, asyncio.TimeoutError, ValueError):
            pass
        state.kv_usage = None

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
            timed = event is not None or self.policy != "requests"
            started = time.perf_counter_ns() if timed else 0
            identity = request.headers.get("Content-Encoding", "identity").lower() == "identity"
            key = None
            work = None
            if body and identity and self.policy != "requests":
                work = estimate_work(body, self.context_len, self.policy in ("prefix", "hybrid"))
            elif body and identity and request.path == "/v1/chat/completions":
                key = session_key(body)
            if work is not None:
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
            headers = forwarded_headers(request.headers, omit=("host", "content-length"))
            if event is not None:
                headers = [(name, value) for name, value in headers if name.lower() != "x-request-id"]
                headers.append(("X-Request-Id", event["id"]))
                event.update(upload_and_selection_s=time.time() - event["start_ts"], router_queue_s=0,
                             policy=self.policy, decision_us=elapsed / 1000)
                if work is not None:
                    event.update(estimated_prompt_tokens=work.prompt, estimated_output_budget=work.output)
            response = await self.forward(first, request, body, headers, event, reason, work)
            if response is not None:
                return response
            # A connector failure happens before the request is sent.
            remaining = [item for item in self.backends if item is not first]
            if work is None:
                remaining.sort(key=LOAD)
            while remaining:
                backend = self.select_experimental(work, remaining)[0] if work is not None else remaining[0]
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
            "backends": [asdict(backend) for backend in self.backends],
        }
        if self.policy != "requests":
            now = time.monotonic()
            for backend in result["backends"]:
                state = self.routing[backend["url"]]
                backend.update(
                    estimated_work=state.workload(backend["in_flight"]), estimated_pending_prompt=state.prompt,
                    estimated_remaining_output=state.output, observed_generating=state.generating,
                    kv_usage=state.kv_usage if now - state.kv_at <= KV_MAX_AGE else None,
                    kv_capacity_tokens=state.capacity,
                )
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
    app.router.add_post("/v1/chat/completions", router.proxy)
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
