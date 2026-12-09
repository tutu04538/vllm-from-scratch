"""Summarize completed 004 and batch-1 compressor A/B runs."""
import json
import sys
from pathlib import Path
from statistics import mean, median

root = Path(sys.argv[1])
arms = ('cute1', 'triton1', 'triton2', 'cute2')
reference = None
single_reference = None
result = {}
for arm in arms:
    path = root / arm
    if not (path / 'complete').exists():
        raise SystemExit(f'incomplete arm: {arm}')
    record = json.loads((path / 'long.json').read_text())
    rows = {str(row['index']): row['token_ids'] for row in record['rows']}
    if len(rows) != 256 or sum(map(len, rows.values())) != 1036617 or record['input_tokens'] != 132020 or record['errors'] != 0:
        raise SystemExit(f'unexpected 004 workload or error in {arm}')
    hashes = json.loads((path / 'input-hashes.json').read_text())
    if reference is None:
        reference, reference_hashes = rows, hashes
    if hashes != reference_hashes:
        raise SystemExit(f'input hashes differ: {arm}')
    different = [key for key in rows if rows[key] != reference[key]]
    single = json.loads((path / 'single-request.json').read_text())
    single_tokens = {(row['input'], row['repeat']): row['token_ids'] for row in single}
    if single_reference is None:
        single_reference = single_tokens
    if single_tokens.keys() != single_reference.keys():
        raise SystemExit(f'batch-1 workload differs: {arm}')
    result[arm] = {'output_tok_s': record['output_tok_s'], 'wall_s': record['wall_s'],
                   'mean_ttft_ms': record['mean_ttft_ms'], 'mean_tpot_ms': record['mean_tpot_ms'],
                   'long_different_requests': len(different),
                   'batch1_different_requests': sum(single_tokens[k] != single_reference[k] for k in single_tokens),
                   'batch1_median_tok_s': {str(context): median(row['decode_tok_s'] for row in single
                                             if row['input'] == context)
                                            for context in (128, 512, 4096)}}
    print(arm, json.dumps(result[arm]), flush=True)
for backend in ('cute', 'triton'):
    print(backend, 'mean_long_tok_s', mean(result[a]['output_tok_s'] for a in arms if a.startswith(backend)))
(root / 'summary.json').write_text(json.dumps(result, indent=2))
