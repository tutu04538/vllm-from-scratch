"""Sequential SSE decode timing with the same token workload and client as 004."""

import argparse
import asyncio
import json
import sys
from pathlib import Path

import aiohttp


async def measure(args):
    sys.path.insert(0, str(args.baseline.resolve()))
    from sweep import request

    cases = json.loads((args.baseline / "seed42-256.json").read_text())
    base = [token for ids, _ in cases for token in ids][:4096]
    url = f"http://127.0.0.1:{args.port}"
    contexts = (128, 512, 4096)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300)) as session:
        for length in contexts:
            await request(session, url, base[:length], 32)
        rows = []
        for repeat in range(args.repeats):
            for length in contexts:
                row = await request(session, url, base[:length], 256, full_ids=True)
                assert row["first_chunk_tokens"] == 1 and len(row["first_ids"]) == 256
                row["token_ids"] = row.pop("first_ids")
                row.update(repeat=repeat + 1, decode_tok_s=1000 / row["tpot"])
                rows.append(row)
        (args.output / "single-request.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    asyncio.run(measure(parser.parse_args()))
