"""Require exact per-token equivalence between two 8-rank correctness runs."""
import json
import sys
from pathlib import Path

a, b = (Path(x) for x in sys.argv[1:])
for rank in range(8):
    left = json.loads((a / f'rank-{rank}.json').read_text())
    right = json.loads((b / f'rank-{rank}.json').read_text())
    if left != right:
        for mode in left:
            for context, expected in left[mode].items():
                actual = right[mode][context]
                for pos, (x, y) in enumerate(zip(expected, actual)):
                    if x != y:
                        raise SystemExit(f'rank {rank}, {mode}, context {context}, token {pos}: {x} != {y}')
                if len(expected) != len(actual):
                    raise SystemExit(f'rank {rank}, {mode}, context {context}: length differs')
        raise SystemExit(f'rank {rank}: output structure differs')
    print(f'rank {rank}: all histories identical', flush=True)
