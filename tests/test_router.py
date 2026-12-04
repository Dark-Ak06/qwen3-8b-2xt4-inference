import asyncio
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from aiohttp import ClientSession, ClientTimeout, web
from aiohttp.test_utils import TestServer
from yarl import URL

from server.router import Router, create_app, engine_counts, estimate_work, frame_count, metric_sample, session_key
from tools.mock_backend import create_app as mock_backend


CHAT = "/v1/chat/completions"
COMPLETIONS = "/v1/completions"
MESSAGES = [{"role": "system", "content": "You are helpful."}, {"role": "user", "content": "Hi"}]


class RouterTests(unittest.IsolatedAsyncioTestCase):
    async def start_server(self, app):
        server = TestServer(app)
        await server.start_server()
        self.addAsyncCleanup(server.close)
        return server

    async def start_stack(self, apps=None, *, client_timeout=5, **settings):
        if apps is None:
            apps = [mock_backend("0"), mock_backend("1")]
        backends = [await self.start_server(app) for app in apps]
        config = {
            "BACKENDS": ",".join(str(server.make_url("/")) for server in backends),
            "MARGIN": "1",
            "IDLE_THRESHOLD": "0",
            "PREFERRED_IDLE": "0",
            "MAX_INFLIGHT": "64",
            "ROUTER_POLICY": "requests",
            "ROUTER_ADAPTIVE": "0",
            "ROUTER_ESTIMATOR": "legacy",
            "ROUTER_CAPACITY_TOKENS": "",
            **settings,
        }
        with patch.dict(os.environ, config):
            router = await self.start_server(create_app())
        self.client = ClientSession(base_url=router.make_url("/"), timeout=ClientTimeout(total=client_timeout))
        self.addAsyncCleanup(self.client.close)
        self.router_address = (router.host, router.port)
        return backends

    async def stats(self):
        async with self.client.get("/stats") as response:
            return await response.json()

    async def adaptive_state(self, predicate):
        async def wait():
            while True:
                stats = await self.stats()
                if predicate(stats):
                    return stats
                await asyncio.sleep(0.005)

        return await asyncio.wait_for(wait(), 2)

    async def test_models_and_health(self):
        await self.start_stack()
        stats = await self.stats()
        self.assertFalse(stats["adaptive"]["enabled"])
        self.assertEqual(stats["estimator"], "legacy")
        async with self.client.get("/health") as response:
            self.assertEqual(response.status, 200)
        async with self.client.get("/v1/models") as response:
            self.assertEqual(response.status, 200)
            self.assertEqual((await response.json())["data"][0]["id"], "qwen3-8b")

    async def test_diagnostic_event_tracks_sticky_request_and_first_token(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "events.jsonl"
            await self.start_stack(ROUTER_EVENT_LOG=str(path))
            async with self.client.post(CHAT, json={"messages": MESSAGES, "stream": True, "max_tokens": 2}) as response:
                self.assertIn(b"data: [DONE]", await response.read())
            event = json.loads(path.read_text())
            self.assertEqual(event["reason"], "sticky_hit")
            self.assertEqual(event["status"], 200)
            self.assertEqual(event["router_queue_s"], 0)
            self.assertGreaterEqual(event["ttft_s"], 0)
            self.assertTrue(event["id"])

    async def test_stream_and_non_stream_usage_and_exact_max_tokens(self):
        await self.start_stack()
        for endpoint in (CHAT, COMPLETIONS):
            for stream in (True, False):
                with self.subTest(endpoint=endpoint, stream=stream):
                    payload = {
                        "max_tokens": 6, "ignore_eos": True, "stream": stream,
                        "stream_options": {"include_usage": True},
                        **({"messages": MESSAGES} if endpoint == CHAT else {"prompt": "Hi"}),
                    }
                    async with self.client.post(endpoint, json=payload) as response:
                        self.assertEqual(response.status, 200)
                        if not stream:
                            result = await response.json()
                            choice = result["choices"][0]
                            text = choice["message"]["content"] if endpoint == CHAT else choice["text"]
                            self.assertEqual(len(text.split()), 6)
                            self.assertEqual(choice["finish_reason"], "length")
                            self.assertEqual(result["usage"]["completion_tokens"], 6)
                            continue
                        self.assertEqual(response.content_type, "text/event-stream")
                        lines = [line[6:] async for line in response.content if line.startswith(b"data: ")]
                        self.assertEqual(lines.pop(), b"[DONE]\n")
                        *tokens, finish, usage = map(json.loads, lines)
                        self.assertEqual(len(tokens), 6)
                        for token in tokens:
                            choice = token["choices"][0]
                            text = choice["delta"]["content"] if endpoint == CHAT else choice["text"]
                            self.assertEqual(text, " tok")
                        self.assertEqual(finish["choices"][0]["finish_reason"], "length")
                        self.assertEqual(usage["choices"], [])
                        self.assertEqual(usage["usage"]["completion_tokens"], 6)

    async def test_mock_stops_at_eos_without_ignore_eos(self):
        await self.start_stack()
        async with self.client.post(COMPLETIONS, json={"max_tokens": 6}) as response:
            result = await response.json()
            self.assertEqual(result["choices"][0]["finish_reason"], "stop")
            self.assertEqual(result["usage"]["completion_tokens"], 3)

    async def test_forwards_body_and_sse_bytes_without_waiting_for_full_stream(self):
        release = asyncio.Event()
        received = []
        first = b': heartbeat\r\ndata: { "choices": ['
        rest = b'] }\r\n\r\ndata: { "usage": {"completion_tokens": 6}, "choices": [] }\r\n\r\ndata: [DONE]\r\n\r\n'

        async def raw_backend(request):
            received.append((await request.read(), request.rel_url.raw_query_string))
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(first)
            await release.wait()
            await response.write(rest)
            return response

        backend = web.Application()
        backend.router.add_post(CHAT, raw_backend)
        await self.start_stack([backend], ROUTER_POLICY="tokens")
        body = (b'{ "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 6, '
                b'"temperature": 0.5, "ignore_eos": true, "stream": true, '
                b'"stream_options": {"include_usage": true}, "chat_template_kwargs": {"enable_thinking": false} }')
        try:
            url = URL(CHAT + "?q=a%2Fb", encoded=True)
            async with self.client.post(url, data=body, headers={"Content-Type": "application/json"}) as response:
                self.assertEqual(await asyncio.wait_for(response.content.readexactly(len(first)), 2), first)
                self.assertEqual(received, [(body, "q=a%2Fb")])
                release.set()
                self.assertEqual(await response.read(), rest)
        finally:
            release.set()

    async def test_rejects_at_capacity_and_reports_counters(self):
        await self.start_stack([mock_backend(token_delay=0.1)], MAX_INFLIGHT="1")
        payload = {"max_tokens": 100, "ignore_eos": True, "stream": True}
        async with self.client.post(COMPLETIONS, json=payload) as active:
            self.assertEqual(active.status, 200)
            async with self.client.post(COMPLETIONS, json=payload) as response:
                self.assertEqual(response.status, 429)
                self.assertEqual(response.headers["Retry-After"], "1")
            stats = await self.stats()
            self.assertEqual(stats["in_flight"], 1)
            self.assertEqual(stats["rejected"], 1)
            self.assertEqual(stats["backends"][0]["requests"], 1)
            self.assertEqual(stats["backends"][0]["in_flight"], 1)

    async def test_incomplete_upload_reserves_slot_until_client_disconnects(self):
        await self.start_stack([mock_backend()], MAX_INFLIGHT="1")
        _, writer = await asyncio.open_connection(*self.router_address)

        async def wait_for_inflight(expected):
            while (await self.stats())["in_flight"] != expected:
                await asyncio.sleep(0.01)

        try:
            writer.write(
                b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                b"Content-Type: application/json\r\nContent-Length: 200\r\n\r\n{"
            )
            await writer.drain()
            await asyncio.wait_for(wait_for_inflight(1), timeout=2)
            async with self.client.post(CHAT, json={}) as response:
                self.assertEqual(response.status, 429)
        finally:
            writer.close()
            await writer.wait_closed()
        await asyncio.wait_for(wait_for_inflight(0), timeout=2)
        self.assertEqual((await self.stats())["backends"][0]["requests"], 0)

    async def test_sticky_uses_first_system_and_user_across_turns(self):
        await self.start_stack()
        expected = session_key(json.dumps({"messages": MESSAGES}).encode()) % 2
        later_turn = MESSAGES + [
            {"role": "assistant", "content": "Hello!"}, {"role": "user", "content": "Another question"},
            {"role": "system", "content": "Later system message"},
        ]
        for messages in (MESSAGES, later_turn, MESSAGES):
            async with self.client.post(CHAT, json={"messages": messages}) as response:
                self.assertEqual(response.headers["X-Backend-ID"], str(expected))
                await response.read()

    async def test_overloaded_sticky_backend_falls_back_to_least_loaded(self):
        await self.start_stack([mock_backend("0", token_delay=0.1), mock_backend("1", token_delay=0.1)], MARGIN="0")
        payload = {"messages": MESSAGES, "stream": True, "max_tokens": 100, "ignore_eos": True}
        sticky = session_key(json.dumps(payload).encode()) % 2
        async with self.client.post(CHAT, json=payload) as first:
            self.assertEqual(first.headers["X-Backend-ID"], str(sticky))
            async with self.client.post(CHAT, json={"messages": MESSAGES, "max_tokens": 1}) as second:
                self.assertEqual(second.headers["X-Backend-ID"], str(1 - sticky))

    async def test_idle_prefers_configured_replica(self):
        sticky = session_key(json.dumps({"messages": MESSAGES}).encode()) % 2
        preferred = str(1 - sticky)
        await self.start_stack(IDLE_THRESHOLD="1", PREFERRED_IDLE=preferred)
        async with self.client.post(CHAT, json={"messages": MESSAGES}) as response:
            self.assertEqual(response.headers["X-Backend-ID"], preferred)

    async def test_backend_down_health_failover_and_gateway_error(self):
        first, second = await self.start_stack(IDLE_THRESHOLD="1")
        await first.close()
        async with self.client.get("/health") as response:
            self.assertEqual(response.status, 503)
        async with self.client.post(COMPLETIONS, json={"max_tokens": 1}) as response:
            self.assertEqual(response.status, 200)
            self.assertEqual(response.headers["X-Backend-ID"], "1")
            await response.read()
        stats = await self.stats()
        self.assertEqual(stats["backends"][0]["errors"], 1)
        self.assertEqual(stats["backends"][1]["completed"], 1)
        await second.close()
        async with self.client.get("/v1/models") as response:
            self.assertEqual(response.status, 502)

    async def test_client_disconnect_cancels_upstream_before_first_byte(self):
        opened = asyncio.Event()
        closed = asyncio.Event()

        async def blocking_backend(request):
            await request.read()
            opened.set()
            try:
                await asyncio.Future()
            finally:
                closed.set()

        backend = web.Application(handler_args={"handler_cancellation": True})
        backend.router.add_post(CHAT, blocking_backend)
        await self.start_stack([backend])
        request = asyncio.ensure_future(self.client.post(CHAT, json={"messages": MESSAGES}))
        try:
            await asyncio.wait_for(opened.wait(), 2)
        finally:
            request.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await request
        await asyncio.wait_for(closed.wait(), 2)
        stats = await self.stats()
        self.assertEqual(stats["in_flight"], 0)
        self.assertEqual(stats["backends"][0]["cancelled"], 1)

    async def test_client_disconnect_cancels_upstream_during_stream(self):
        closed = asyncio.Event()

        async def blocking_stream(request):
            await request.read()
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            try:
                await response.write(b"data: role\n\nda")
                await response.write(b"ta: first\n\n")
                await asyncio.Future()
            finally:
                closed.set()

        backend = web.Application(handler_args={"handler_cancellation": True})
        backend.router.add_post(CHAT, blocking_stream)
        await self.start_stack([backend], ROUTER_POLICY="tokens")
        async with self.client.post(CHAT, json={"stream": True, "messages": MESSAGES, "max_tokens": 10}) as response:
            self.assertEqual(await response.content.readline(), b"data: role\n")
            self.assertEqual(await response.content.readline(), b"\n")
            self.assertEqual(await response.content.readline(), b"data: first\n")
            active = (await self.stats())["backends"][0]
            self.assertEqual(active["estimated_pending_prompt"], 0)
            self.assertEqual(active["estimated_remaining_output"], 9)
            self.assertEqual(active["observed_generating"], 1)
        await asyncio.wait_for(closed.wait(), 2)
        stats = await self.stats()
        self.assertEqual(stats["in_flight"], 0)
        self.assertEqual(stats["backends"][0]["cancelled"], 1)
        self.assertEqual(stats["backends"][0]["estimated_work"], 0)
        self.assertEqual(stats["backends"][0]["observed_generating"], 0)

    def held_backend(self, index, release, arrivals=None):
        async def handler(request):
            payload = await request.json()
            if arrivals is not None:
                arrivals.append(payload.get("marker"))
            response = web.StreamResponse(headers={"X-Backend-ID": str(index)})
            await response.prepare(request)
            if payload.get("stream"):
                await release.wait()
            return response

        backend = web.Application()
        backend.router.add_post(CHAT, handler)
        return backend

    async def test_tokens_balance_unequal_work_at_equal_inflight(self):
        release = asyncio.Event()
        self.addCleanup(release.set)
        await self.start_stack([self.held_backend(i, release) for i in range(2)], ROUTER_POLICY="tokens")

        def request(text, budget, stream):
            return self.client.post(CHAT, json={
                "messages": [{"role": "user", "content": text}],
                "max_completion_tokens": budget, "stream": stream,
            })

        try:
            async with request("long prompt " * 1200, 700, True) as long:
                self.assertEqual(long.headers["X-Backend-ID"], "0")
                async with request("short", 30, True) as short:
                    self.assertEqual(short.headers["X-Backend-ID"], "1")
                    async with request("probe", 8, False) as probe:
                        self.assertEqual(probe.headers["X-Backend-ID"], "1")
                    stats = await self.stats()
                    self.assertEqual([item["in_flight"] for item in stats["backends"]], [1, 1])
                    self.assertGreater(stats["backends"][0]["estimated_work"],
                                       stats["backends"][1]["estimated_work"])
                    self.assertEqual(stats["routing"]["decisions"], 3)
                    self.assertGreater(stats["routing"]["mean_decision_us"], 0)
                    release.set()
                    await short.read()
                await long.read()
        finally:
            release.set()
        self.assertEqual([item["estimated_work"] for item in (await self.stats())["backends"]], [0, 0])

    async def test_prefix_locality_prefers_recent_reuse(self):
        release = asyncio.Event()
        self.addCleanup(release.set)
        await self.start_stack([self.held_backend(i, release) for i in range(2)], ROUTER_POLICY="prefix")
        prefix = "common system prompt " * 150

        def request(system, user, stream=False):
            return self.client.post(CHAT, json={
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "max_tokens": 1, "stream": stream,
            })

        try:
            async with request(prefix, "first turn") as warmup:
                self.assertEqual(warmup.headers["X-Backend-ID"], "0")
                await warmup.read()
            async with request("other", "block the preferred replica", stream=True) as held:
                self.assertEqual(held.headers["X-Backend-ID"], "0")
                async with request(prefix, "new question with the same system prefix") as same_prefix:
                    self.assertEqual(same_prefix.headers["X-Backend-ID"], "0")
                async with request("unseen prefix", "different") as new_prefix:
                    self.assertEqual(new_prefix.headers["X-Backend-ID"], "1")
        finally:
            release.set()

    async def test_kv_routes_using_live_occupancy_and_capacity(self):
        apps = []
        for index in range(2):
            async def metrics(request, replica=index):
                return web.Response(body=(
                    f'vllm:kv_cache_usage_perc{{engine="0"}} {[0.9, 0.2][replica]}\n'
                    f'vllm:cache_config_info{{block_size="64",kv_cache_size_tokens="{40000 + replica * 1000}"}} 1\n'
                ).encode())

            app = mock_backend(str(index))
            app.router.add_get("/metrics", metrics)
            apps.append(app)
        await self.start_stack(apps, ROUTER_POLICY="kv")

        async def loaded():
            while True:
                stats = await self.stats()
                if all(backend["kv_usage"] is not None for backend in stats["backends"]):
                    return stats
                await asyncio.sleep(0.01)

        stats = await asyncio.wait_for(loaded(), 2)
        self.assertEqual([item["kv_capacity_tokens"] for item in stats["backends"]], [40000, 41000])
        async with self.client.post(COMPLETIONS, json={"prompt": "Hi", "max_tokens": 1}) as response:
            self.assertEqual(response.headers["X-Backend-ID"], "1")

    async def test_token_work_released_on_connector_failure_and_recovery(self):
        first, _ = await self.start_stack(ROUTER_POLICY="tokens")
        await first.close()
        for _ in range(2):
            async with self.client.post(COMPLETIONS, json={"prompt": "Hi", "max_tokens": 1}) as response:
                self.assertEqual(response.headers["X-Backend-ID"], "1")
                await response.read()
        stats = await self.stats()
        self.assertEqual([item["estimated_work"] for item in stats["backends"]], [0, 0])
        self.assertEqual(stats["backends"][0]["errors"], 1)
        self.assertEqual(stats["backends"][1]["completed"], 2)

    def adaptive_backend(self, release, arrivals=None):
        backend = self.held_backend(0, release, arrivals)

        async def metrics(request):
            return web.Response(text=(
                'vllm:kv_cache_usage_perc{engine="0"} 0.95\n'
                'vllm:num_requests_running{engine="0"} 0\n'
                'vllm:num_requests_waiting{engine="0"} 0\n'
                'vllm:cache_config_info{kv_cache_size_tokens="250"} 1\n'
            ))

        backend.router.add_get("/metrics", metrics)
        return backend

    async def test_adaptive_queue_releases_in_order_when_tokens_free(self):
        gate_wait = patch("server.router.ADAPTIVE_WAIT", 2)
        gate_wait.start()
        self.addCleanup(gate_wait.stop)
        release = asyncio.Event()
        arrivals = []
        await self.start_stack([self.adaptive_backend(release, arrivals)], ROUTER_ADAPTIVE="1", MAX_NUM_SEQS="2")
        await self.adaptive_state(lambda stats: stats["backends"][0]["telemetry_fresh"])
        payload = {"messages": [{"role": "user", "content": "x" * 800}], "max_tokens": 8}
        try:
            async with self.client.post(CHAT, json={**payload, "stream": True}) as held:
                first = asyncio.create_task(self.client.post(CHAT, json={**payload, "marker": "first"}))
                await self.adaptive_state(lambda stats: stats["adaptive"]["queued"] == 1)
                second = asyncio.create_task(self.client.post(CHAT, json={**payload, "marker": "second"}))
                await self.adaptive_state(lambda stats: stats["adaptive"]["queued"] == 2)
                release.set()
                async with await first as response:
                    self.assertEqual(response.status, 200)
                async with await second as response:
                    self.assertEqual(response.status, 200)
                await held.read()
        finally:
            release.set()
        stats = await self.adaptive_state(lambda stats: not stats["in_flight"])
        self.assertEqual(stats["adaptive"]["waited"], 2)
        self.assertEqual(stats["adaptive"]["spilled"], 0)
        self.assertEqual(stats["backends"][0]["estimated_admitted_tokens"], 0)
        self.assertEqual(arrivals, [None, "first", "second"])

    async def test_adaptive_cancelled_waiter_creates_no_engine_attempt(self):
        gate_wait = patch("server.router.ADAPTIVE_WAIT", 2)
        gate_wait.start()
        self.addCleanup(gate_wait.stop)
        release = asyncio.Event()
        await self.start_stack([self.adaptive_backend(release)], ROUTER_ADAPTIVE="1", MAX_NUM_SEQS="2")
        await self.adaptive_state(lambda stats: stats["backends"][0]["telemetry_fresh"])
        payload = {"messages": [{"role": "user", "content": "x" * 800}], "max_tokens": 8}
        try:
            async with self.client.post(CHAT, json={**payload, "stream": True}) as held:
                queued = asyncio.create_task(self.client.post(CHAT, json=payload))
                await self.adaptive_state(lambda stats: stats["adaptive"]["queued"] == 1)
                queued.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await queued
                stats = await self.adaptive_state(lambda stats: not stats["adaptive"]["queued"])
                self.assertEqual(stats["adaptive"]["cancelled"], 1)
                self.assertEqual(stats["backends"][0]["requests"], 1)
                release.set()
                await held.read()
        finally:
            release.set()
        self.assertEqual((await self.stats())["backends"][0]["estimated_admitted_tokens"], 0)

    async def test_adaptive_spills_after_bounded_wait_and_keeps_hard_limit(self):
        release = asyncio.Event()
        await self.start_stack([self.adaptive_backend(release)], ROUTER_ADAPTIVE="1", MAX_NUM_SEQS="2")
        await self.adaptive_state(lambda stats: stats["backends"][0]["telemetry_fresh"])
        payload = {"messages": [{"role": "user", "content": "x" * 800}], "max_tokens": 8, "stream": True}
        try:
            async with self.client.post(CHAT, json=payload) as first:
                async with self.client.post(CHAT, json=payload) as second:
                    self.assertEqual(second.status, 200)
                    async with self.client.post(CHAT, json=payload) as blocked:
                        self.assertEqual(blocked.status, 429)
                        self.assertEqual(blocked.headers["Retry-After"], "1")
                    stats = await self.stats()
                    self.assertEqual(stats["adaptive"]["spilled"], 1)
                    self.assertEqual(stats["adaptive"]["rejected"], 1)
                    self.assertEqual(stats["backends"][0]["in_flight"], 2)
                    release.set()
                    await second.read()
                await first.read()
        finally:
            release.set()

    async def test_adaptive_accepts_32_concurrent_non_stream_requests_without_429(self):
        unblock = asyncio.Event()
        entered = asyncio.Event()
        active = 0

        async def held(request):
            nonlocal active
            body = await request.json()
            self.assertFalse(body["stream"])
            active += 1
            if active == 32:
                entered.set()
            await unblock.wait()
            return web.json_response({"ok": True})

        apps = []
        for _ in range(2):
            app = web.Application()
            app.router.add_post(CHAT, held)
            apps.append(app)
        await self.start_stack(apps, client_timeout=15, ROUTER_ADAPTIVE="1", MAX_NUM_SEQS="32")
        payload = {"messages": MESSAGES, "stream": False}
        tasks = [asyncio.create_task(self.client.post(CHAT, json=payload)) for _ in range(32)]
        try:
            await asyncio.wait_for(entered.wait(), 10)
            stats = await self.stats()
            self.assertEqual(stats["in_flight"], 32)
            self.assertFalse(stats["adaptive"]["rejected"])
        finally:
            unblock.set()
            for response in await asyncio.gather(*tasks):
                async with response:
                    self.assertEqual(response.status, 200)
                    self.assertTrue((await response.json())["ok"])

    async def test_adaptive_v2_reserves_requested_budget_and_sends_original_body(self):
        arrived = asyncio.Event()
        release = asyncio.Event()
        received = []

        async def handler(request):
            received.append(await request.read())
            arrived.set()
            await release.wait()
            return web.json_response({"ok": True})

        app = web.Application()
        app.router.add_post(CHAT, handler)
        body = json.dumps({
            "messages": [{"role": "user", "content": "A long example " * 3500}],
            "max_tokens": 111,
            "max_completion_tokens": 37,
            "ignore_eos": True,
        }).encode()
        with TemporaryDirectory() as temp:
            log = Path(temp) / "events.jsonl"
            await self.start_stack([app], ROUTER_ADAPTIVE="1", ROUTER_ESTIMATOR="v2", ROUTER_EVENT_LOG=str(log))
            task = asyncio.create_task(self.client.post(CHAT, data=body,
                                                       headers={"Content-Type": "application/json"}))
            try:
                await asyncio.wait_for(arrived.wait(), 2)
                stats = await self.stats()
                self.assertEqual(stats["policy"], "requests")
                self.assertEqual(stats["estimator"], "v2")
                self.assertEqual(stats["backends"][0]["estimated_remaining_output"], 37)
                self.assertEqual(stats["backends"][0]["estimated_admitted_tokens"], 8192 + 37)
                self.assertEqual(received, [body])
            finally:
                release.set()
                async with await task as response:
                    self.assertEqual(response.status, 200)
                    await response.read()
            stats = await self.adaptive_state(lambda state: not state["in_flight"])
            self.assertEqual(stats["backends"][0]["estimated_admitted_tokens"], 0)
            event = json.loads(log.read_text())
            self.assertEqual((event["estimator"], event["estimated_output_budget"]), ("v2", 37))


class RoutingPolicyTests(unittest.TestCase):
    def create_router(self, policy, **extra):
        with patch.dict(os.environ, {"ROUTER_POLICY": policy, "ROUTER_ADAPTIVE": "0", "PREFERRED_IDLE": "0",
                                    "ROUTER_CAPACITY_TOKENS": "", "ROUTER_ESTIMATOR": "legacy", **extra}):
            return Router()

    def test_estimator_preserves_budget_with_token_ids_and_chat(self):
        exact = estimate_work(b'{"prompt":[1,2,3],"max_tokens":4,"n":2}', 8192, False)
        self.assertEqual((exact.prompt, exact.output), (3, 8))
        chat = estimate_work(b'{"messages":[{"content":"test"}],"max_completion_tokens":40}', 32, True)
        self.assertEqual((chat.prompt, chat.output), (13, 19))
        self.assertIsNone(estimate_work(b'{', 8192, False))

    def test_v2_estimates_mostly_ascii_prompt_with_sparse_unicode(self):
        text = "This is a sentence with ordinary English and punctuation. " * 420
        body = json.dumps({"messages": [{"role": "user", "content": text + "’"}], "max_tokens": 57}).encode()
        legacy = estimate_work(body, 8192, False)
        improved = estimate_work(body, 8192, False, estimator="v2")
        self.assertEqual((legacy.prompt, legacy.output), (8192, 0))
        self.assertLess(improved.prompt, 8192)
        self.assertEqual(improved.output, 57)

    def test_v2_accounts_for_chat_framing_without_subtracting_estimated_prefill(self):
        payload = {
            "messages": [{"role": "system", "content": "Polite"}, {"role": "user", "content": "x" * 2048}],
            "max_completion_tokens": 28, "max_tokens": 3, "n": 2,
        }
        bounded = estimate_work(json.dumps(payload).encode(), 64, False, estimator="v2")
        self.assertEqual((bounded.prompt, bounded.output), (64, 56))
        payload["truncate_prompt_tokens"] = 16
        truncated = estimate_work(json.dumps(payload).encode(), 64, False, estimator="v2")
        self.assertEqual((truncated.prompt, truncated.output), (16, 56))
        short = {"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 5}
        standard = estimate_work(json.dumps(short).encode(), 64, False, estimator="v2")
        short["chat_template_kwargs"] = {"enable_thinking": False}
        fenced = estimate_work(json.dumps(short).encode(), 64, False, estimator="v2")
        self.assertGreater(fenced.prompt, standard.prompt)
        short["add_generation_prompt"] = False
        no_header = estimate_work(json.dumps(short).encode(), 64, False, estimator="v2")
        self.assertLess(no_header.prompt, standard.prompt)
        self.assertEqual({standard.output, fenced.output, no_header.output}, {5})

    def test_v2_estimates_each_completion_batch_prompt_and_choice(self):
        short = [1, 2]
        long = list(range(40))
        payload = {"prompt": [long, short], "truncate_prompt_tokens": 8, "max_tokens": 11,
                   "max_completion_tokens": 3, "n": 2}
        work = estimate_work(json.dumps(payload).encode(), 32, False, estimator="v2", path=COMPLETIONS)
        self.assertEqual((work.prompt, work.output), (10, 44))
        payload["prompt"] = ["First prompt", "Another prompt"]
        self.assertEqual(estimate_work(json.dumps(payload).encode(), 32, False, estimator="v2").output, 44)
        self.assertEqual(estimate_work(b'{"prompt":[1,2,3]}', 32, False, estimator="v2").output, 16)
        zero = estimate_work(b'{"prompt":[1,2,3],"max_tokens":0}', 32, False, estimator="v2")
        self.assertEqual((zero.prompt, zero.output), (3, 0))

    def test_kv_stale_or_missing_falls_back_to_work_and_uses_capacity(self):
        router = self.create_router("kv", ROUTER_CAPACITY_TOKENS="40000,20000")
        work = estimate_work(b'{"prompt":"abcd","max_tokens":30}', 8192, False)
        for state in router.routing.values():
            state.kv_usage = 0.3
            state.kv_at = time.monotonic()
            state.output = 40
        self.assertEqual(router.select_experimental(work, router.backends), (router.backends[0], "kv_pressure"))
        router.routing[router.backends[0].url].output = 400
        router.routing[router.backends[0].url].kv_at -= 10
        self.assertEqual(router.select_experimental(work, router.backends),
                         (router.backends[1], "kv_unavailable_tokens"))
        self.assertEqual(metric_sample(b"vllm:kv_cache_usage_perc NaN\n"), (None, None))

    def test_kv_scrape_retains_reservations_created_while_fetching(self):
        router = self.create_router("kv")
        state = router.routing[router.backends[0].url]
        with patch("server.router.time.monotonic", side_effect=[100, 102, 103]):
            old = state.reserve_kv(500)
            concurrent = state.reserve_kv(700)
            state.observe_kv(0.4, 44032, started=101)
        self.assertEqual(state.kv_reserved, 700)
        state.release_kv(old)
        self.assertEqual(state.kv_reserved, 700)
        state.release_kv(concurrent)
        self.assertEqual(state.kv_reserved, 0)

    def test_hybrid_prefers_prefix_until_token_cost_outweighs_it(self):
        router = self.create_router("hybrid")
        body = json.dumps({"prompt": "reusable " * 300, "max_tokens": 30}).encode()
        work = estimate_work(body, 8192, True)
        cached = router.routing[router.backends[1].url]
        cached.remember(work, time.monotonic())
        self.assertIs(router.select_experimental(work, router.backends)[0], router.backends[1])
        cached.output = 2000
        self.assertIs(router.select_experimental(work, router.backends)[0], router.backends[0])

    def test_failed_replica_reenters_ranking_after_cooldown(self):
        router = self.create_router("tokens")
        work = estimate_work(b'{"prompt":"hello","max_tokens":1}', 8192, False)
        preferred = router.routing[router.backends[0].url]
        preferred.retry_after = time.monotonic() + 10
        self.assertIs(router.select_experimental(work, router.backends)[0], router.backends[1])
        preferred.retry_after = time.monotonic() - 1
        self.assertIs(router.select_experimental(work, router.backends)[0], router.backends[0])

    def test_frame_count_handles_split_markers_and_coalesced_frames(self):
        chunks = (b"da", b"ta: r\n\n", b"da", b'ta: a\n\ndata: b\n\ndata: c\n\n')
        tail = b"\n"
        frames = []
        for chunk in chunks:
            count, tail = frame_count(tail, chunk)
            frames.append(count)
        self.assertEqual(frames, [0, 1, 0, 3])

    def test_adaptive_alternates_under_fresh_pressure_and_uses_stale_fallback(self):
        router = self.create_router("requests", ROUTER_ADAPTIVE="1", MAX_NUM_SEQS="8",
                                    ROUTER_CAPACITY_TOKENS="40000,40000")
        first, second = router.backends
        first.in_flight = 4
        work = estimate_work(b'{"prompt":"hello","max_tokens":1}', 8192, False)
        state = router.routing[first.url]
        state.kv_usage = 0.99
        state.kv_at = time.monotonic()
        state.running, state.waiting = 4, 8
        self.assertIs(router.admission_candidate(first, router.backends, work, soft=True), second)
        self.assertEqual(state.limits(router.hard_slots, time.monotonic()), (4, 28000, True))
        state.kv_at -= 10
        self.assertEqual(state.limits(router.hard_slots, time.monotonic()), (6, 32000, False))
        self.assertIs(router.admission_candidate(first, router.backends, work, soft=True), first)
        self.assertEqual(engine_counts(b"vllm:num_requests_waiting 2\nvllm:num_requests_running NaN\n"), (None, 2))
