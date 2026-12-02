import asyncio
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from aiohttp import ClientSession, ClientTimeout, web
from aiohttp.test_utils import TestServer
from yarl import URL

from server.router import create_app, session_key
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

    async def start_stack(self, apps=None, **settings):
        if apps is None:
            apps = [mock_backend("0"), mock_backend("1")]
        backends = [await self.start_server(app) for app in apps]
        config = {
            "BACKENDS": ",".join(str(server.make_url("/")) for server in backends),
            "MARGIN": "1",
            "IDLE_THRESHOLD": "0",
            "PREFERRED_IDLE": "0",
            "MAX_INFLIGHT": "64",
            **settings,
        }
        with patch.dict(os.environ, config):
            router = await self.start_server(create_app())
        self.client = ClientSession(base_url=router.make_url("/"), timeout=ClientTimeout(total=5))
        self.addAsyncCleanup(self.client.close)
        self.router_address = (router.host, router.port)
        return backends

    async def stats(self):
        async with self.client.get("/stats") as response:
            return await response.json()

    async def test_models_and_health(self):
        await self.start_stack()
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
        await self.start_stack([backend])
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
                await response.write(b"data: first\n\n")
                await asyncio.Future()
            finally:
                closed.set()

        backend = web.Application(handler_args={"handler_cancellation": True})
        backend.router.add_post(CHAT, blocking_stream)
        await self.start_stack([backend])
        async with self.client.post(CHAT, json={"stream": True, "messages": MESSAGES}) as response:
            self.assertEqual(await response.content.readline(), b"data: first\n")
        await asyncio.wait_for(closed.wait(), 2)
        stats = await self.stats()
        self.assertEqual(stats["in_flight"], 0)
        self.assertEqual(stats["backends"][0]["cancelled"], 1)
