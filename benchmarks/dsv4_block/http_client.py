"""Measure arrival of token-bearing SSE chunks using a client-side clock."""

import json
import time


async def request(session, url, ids, n, force=True, full_ids=False):
    body = dict(model="dsv4", prompt=ids, max_tokens=n, ignore_eos=force,
                temperature=0, stream=True, stream_options={"include_usage": True},
                return_token_ids=True)
    arrivals, tokens = [], []
    usage = None
    start = time.perf_counter()
    async with session.post(url + "/v1/completions", json=body) as response:
        response.raise_for_status()
        async for line in response.content:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            event = json.loads(line[5:])
            if event.get("usage"):
                usage = event["usage"]
            if event.get("choices") and event["choices"][0].get("token_ids"):
                chunk = event["choices"][0]["token_ids"]
                if not tokens:
                    first_chunk = len(chunk)
                tokens.extend(chunk)
                arrivals.append(time.perf_counter())
    assert usage and len(tokens) == usage["completion_tokens"] and usage["prompt_tokens"] == len(ids)
    assert tokens and (not force or n == len(tokens))
    return dict(input=len(ids), n=len(tokens), ttft=(arrivals[0]-start)*1000,
                tpot=(arrivals[-1]-arrivals[0])*1000/max(1,len(tokens)-1),
                wall=time.perf_counter()-start, first_ids=tokens if full_ids else tokens[:16],
                first_chunk_tokens=first_chunk)
