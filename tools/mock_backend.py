import argparse
import asyncio
import json

from aiohttp import web


def create_app(backend_id: str = "0", eos_after: int = 3, token_delay: float = 0) -> web.Application:
    headers = {"X-Backend-ID": backend_id}
    model = "qwen3-8b"

    async def health(request):
        return web.Response()

    async def models(request):
        return web.json_response({
            "object": "list",
            "data": [{"id": model, "object": "model", "created": 0, "owned_by": "mock"}],
        }, headers=headers)

    async def completions(request):
        try:
            payload = await request.json()
            max_tokens = payload.get("max_tokens", 16)
            if type(max_tokens) is not int or max_tokens < 0:
                raise ValueError
        except (AttributeError, ValueError):
            return web.json_response({"error": {"message": "Expected a nonnegative integer max_tokens"}}, status=400)

        count = max_tokens if payload.get("ignore_eos") else min(max_tokens, eos_after)
        reason = "length" if count == max_tokens else "stop"
        usage = {"prompt_tokens": 1, "completion_tokens": count, "total_tokens": count + 1}
        chat = request.path == "/v1/chat/completions"
        model_name = payload.get("model", model)
        base = {"id": f"mock-{backend_id}", "created": 0, "model": model_name}

        if not payload.get("stream"):
            if token_delay:
                await asyncio.sleep(count * token_delay)
            text = " tok" * count
            content = {"message": {"role": "assistant", "content": text}} if chat else {"text": text}
            return web.json_response({
                **base, "object": "chat.completion" if chat else "text_completion",
                "choices": [{"index": 0, "finish_reason": reason, **content}], "usage": usage,
            }, headers=headers)

        options = payload.get("stream_options")
        include_usage = isinstance(options, dict) and options.get("include_usage")
        response = web.StreamResponse(headers={**headers, "Content-Type": "text/event-stream"})
        await response.prepare(request)
        base["object"] = "chat.completion.chunk" if chat else "text_completion"

        async def event(choices, usage_value=None):
            chunk = {**base, "choices": choices}
            if include_usage:
                chunk["usage"] = usage_value
            await response.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")

        for index in range(count):
            if token_delay:
                await asyncio.sleep(token_delay)
            if chat:
                delta = {"content": " tok"}
                if index == 0:
                    delta["role"] = "assistant"
                content = {"delta": delta}
            else:
                content = {"text": " tok"}
            await event([{"index": 0, "finish_reason": None, **content}])

        content = {"delta": {}} if chat else {"text": ""}
        await event([{"index": 0, "finish_reason": reason, **content}])
        if include_usage:
            await event([], usage)
        await response.write(b"data: [DONE]\n\n")
        return response

    app = web.Application(handler_args={"handler_cancellation": True})
    app.router.add_get("/health", health)
    app.router.add_get("/v1/models", models)
    app.router.add_post("/v1/chat/completions", completions)
    app.router.add_post("/v1/completions", completions)
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run a CPU-only fake OpenAI backend.")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--id", default="0")
    parser.add_argument("--eos-after", type=int, default=3)
    parser.add_argument("--token-delay", type=float, default=0, help="Seconds between emitted tokens.")
    args = parser.parse_args()
    if args.eos_after < 0 or args.token_delay < 0:
        parser.error("--eos-after and --token-delay must be nonnegative.")
    web.run_app(create_app(args.id, args.eos_after, args.token_delay), host="127.0.0.1", port=args.port, access_log=None)
