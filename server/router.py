import argparse
import asyncio
from dataclasses import asdict, dataclass
from hashlib import blake2b
import json
import logging
import math
from operator import attrgetter
import os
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
        except (ValueError, AttributeError, TypeError):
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
            yield

    def select_backend(self, key: int | None) -> tuple[Backend, str]:
        active = sum(backend.in_flight for backend in self.backends)
        if active < self.idle_threshold and self.preferred_idle:
            return min(self.preferred_idle, key=LOAD), "idle_preference"
        if key is not None:
            sticky = self.backends[key % len(self.backends)]
            if sticky.in_flight <= active / len(self.backends) + self.margin:
                return sticky, "sticky_hit"
        return min(self.backends, key=LOAD), "least_loaded" if key is None else "sticky_capacity_fallback"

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
            key = None
            if (body and request.path == "/v1/chat/completions"
                    and request.headers.get("Content-Encoding", "identity").lower() == "identity"):
                key = session_key(body)
            first, reason = self.select_backend(key)
            headers = forwarded_headers(request.headers, omit=("host", "content-length"))
            if event is not None:
                headers = [(name, value) for name, value in headers if name.lower() != "x-request-id"]
                headers.append(("X-Request-Id", event["id"]))
                event.update(upload_and_selection_s=time.time() - event["start_ts"], router_queue_s=0)
            response = await self.forward(first, request, body, headers, event, reason)
            if response is not None:
                return response
            # A connector failure happens before the request is sent.
            for backend in sorted((item for item in self.backends if item is not first), key=LOAD):
                response = await self.forward(backend, request, body, headers, event, "connector_retry")
                if response is not None:
                    return response
            return error_response(502, "No inference backend reachable")
        finally:
            self.in_flight -= 1

    async def forward(self, backend, request, body, headers, event, reason) -> web.StreamResponse | None:
        backend.in_flight += 1
        backend.requests += 1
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
                buffer = bytearray() if attempt is not None and upstream.content_type == "text/event-stream" else None
                await downstream.prepare(request)
                async for data in upstream.content.iter_any():
                    if buffer is not None and first_token(buffer, data):
                        attempt["ttft_s"] = time.time() - attempt["start_ts"]
                        buffer = None
                    await downstream.write(data)
                await downstream.write_eof()
                if upstream.status >= 400:
                    backend.errors += 1
                else:
                    backend.completed += 1
                return downstream
        except asyncio.CancelledError:
            backend.cancelled += 1
            if attempt is not None:
                attempt["outcome"] = "client_cancelled"
            raise
        except ClientConnectorError:
            backend.errors += 1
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
        return web.json_response({
            "in_flight": self.in_flight,
            "rejected": self.rejected,
            "backends": [asdict(backend) for backend in self.backends],
        })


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
