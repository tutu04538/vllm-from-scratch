"""Local token-ID SSE endpoint for the paired 004 benchmark."""

import asyncio
import json
import queue
import threading
import uuid
from concurrent.futures import Future

from aiohttp import web


class Streams:
    def __init__(self, port):
        self.incoming = queue.Queue()
        self.consumers = {}
        self.loop = asyncio.new_event_loop()
        self.port = port
        self.started = Future()

    async def completion(self, request):
        body = await request.json()
        ids, limit = body.get("prompt"), body.get("max_tokens")
        if not (
            isinstance(ids, list)
            and ids
            and all(type(i) is int and 0 <= i < 129280 for i in ids)
            and type(limit) is int
            and limit > 0
            and len(ids) + limit <= 9216
            and body.get("temperature") == 0
            and body.get("ignore_eos") is True
            and body.get("stream") is True
        ):
            raise web.HTTPBadRequest(
                text="expected streaming greedy token IDs within the 9216-token context"
            )
        key = request.headers.get("X-Benchmark-ID") or uuid.uuid4().hex
        if key in self.consumers:
            raise web.HTTPConflict(text="duplicate request ID")
        output = asyncio.Queue()
        self.consumers[key] = output
        stream = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        try:
            await stream.prepare(request)
            self.incoming.put(("add", key, ids, limit))
            count = 0
            while True:
                tokens, finish = await output.get()
                count += len(tokens)
                payload = {"choices": [{"token_ids": tokens, "finish_reason": finish}]}
                if finish:
                    payload["usage"] = {
                        "prompt_tokens": len(ids),
                        "completion_tokens": count,
                        "total_tokens": len(ids) + count,
                    }
                await stream.write(b"data: " + json.dumps(payload).encode() + b"\n\n")
                if finish:
                    await stream.write(b"data: [DONE]\n\n")
                    break
        finally:
            self.consumers.pop(key, None)
            self.incoming.put(("closed", key))
        return stream

    def publish(self, events):
        def deliver():
            for key, tokens, finish in events:
                target = self.consumers.get(key)
                if target is not None:
                    target.put_nowait((tokens, finish))

        if events:
            self.loop.call_soon_threadsafe(deliver)

    def start(self):
        async def setup():
            app = web.Application()

            async def health(_request):
                return web.Response(text="ready")

            async def stop(_request):
                self.incoming.put(("stop",))
                return web.Response(text="draining")

            app.router.add_get("/health", health)
            app.router.add_post("/shutdown", stop)
            app.router.add_post("/v1/completions", self.completion)
            self.http = web.AppRunner(app, access_log=None)
            await self.http.setup()
            await web.TCPSite(self.http, "127.0.0.1", self.port).start()

        def serve():
            try:
                self.loop.run_until_complete(setup())
            except Exception as exc:  # noqa: BLE001 - propagate startup failures to rank zero
                self.started.set_exception(exc)
                self.loop.close()
                return
            self.started.set_result(None)
            self.loop.run_forever()
            self.loop.close()

        self.thread = threading.Thread(target=serve, daemon=True)
        self.thread.start()
        self.started.result()

    def poll(self, idle):
        commands = []
        if idle:
            try:
                commands.append(self.incoming.get(timeout=0.1))
            except queue.Empty:
                return commands
        while True:
            try:
                commands.append(self.incoming.get_nowait())
            except queue.Empty:
                return commands

    def close(self):
        asyncio.run_coroutine_threadsafe(self.http.cleanup(), self.loop).result(10)
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join()
