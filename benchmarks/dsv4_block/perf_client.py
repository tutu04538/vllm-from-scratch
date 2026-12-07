"""Replay the exact archived SSE client, prompt IDs and budgets for 004."""

import argparse
import asyncio
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

import aiohttp


class LabelledSession:
    def __init__(self, session, key):
        self.session, self.key = session, key

    def post(self, url, **kwargs):
        return self.session.post(url, headers={"X-Benchmark-ID": self.key}, **kwargs)


async def main(args):
    sys.path.insert(0, str(args.baseline.resolve()))
    from sweep import request, seed_tokens, tokenizer

    short = []
    for i in range(256):
        ids = (seed_tokens * (128 // len(seed_tokens) + 2))[:128]
        ids[1] = tokenizer.encode(str(i), add_special_tokens=False)[0]
        short.append((ids, 256))
    longfile = args.baseline / "seed42-256.json"
    long = json.loads(longfile.read_text())
    assert (len(long), sum(len(x) for x, _ in long), sum(k for _, k in long)) == (
        256,
        132020,
        1036617,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "short-input.json").write_text(json.dumps(short))
    (args.output / "input-hashes.json").write_text(
        json.dumps(
            {
                f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                for f in (
                    longfile,
                    args.output / "short-input.json",
                    args.baseline / "sweep.py",
                )
            },
            indent=2,
        )
    )
    url = f"http://127.0.0.1:{args.port}"
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=86400),
        connector=aiohttp.TCPConnector(limit=0),
    ) as s:
        for _ in range(360):
            try:
                async with s.get(url + "/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except (aiohttp.ClientError, TimeoutError):
                pass
            await asyncio.sleep(1)
        else:
            raise RuntimeError("server did not become healthy")
        for run in args.runs:
            cases = (
                long
                if run == "long"
                else ([(x, 32) for x, _ in short] if run == "profile" else short)
            )
            start = time.perf_counter()
            with (args.output / (run + "-progress.jsonl")).open(
                "w", buffering=1
            ) as journal:

                async def one(i, ids, n, batch=run, beg=start):
                    row = await request(
                        LabelledSession(s, f"{batch}/{i}"), url, ids, n,
                        full_ids=args.full_token_ids,
                    )
                    if args.full_token_ids:
                        row["token_ids"] = row["first_ids"]
                        row["first_ids"] = row["token_ids"][:16]
                    row.update(index=i, finished=time.perf_counter() - beg)
                    journal.write(json.dumps(row) + "\n")
                    return row

                rows = await asyncio.gather(
                    *(one(i, x, n) for i, (x, n) in enumerate(cases))
                )
            wall = time.perf_counter() - start
            total = sum(r["n"] for r in rows)
            record = {
                "run": run,
                "requests": len(rows),
                "errors": 0,
                "input_tokens": sum(r["input"] for r in rows),
                "output_tokens": total,
                "wall_s": wall,
                "output_tok_s": total / wall,
                "mean_ttft_ms": statistics.mean(r["ttft"] for r in rows),
                "mean_tpot_ms": statistics.mean(r["tpot"] for r in rows),
            }
            print(json.dumps(record), flush=True)
            (args.output / (run + ".json")).write_text(
                json.dumps(dict(record, rows=rows))
            )
        if not args.keep:
            async with s.post(url + "/shutdown") as r:
                r.raise_for_status()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, default=38441)
    parser.add_argument("--full-token-ids", action="store_true",
                        help="retain every streamed token for sync/async comparison")
    parser.add_argument("--keep", action="store_true")
    parser.add_argument(
        "--runs",
        nargs="+",
        default=["warmup", "short1", "short2", "short3", "long", "profile"],
    )
    asyncio.run(main(parser.parse_args()))
