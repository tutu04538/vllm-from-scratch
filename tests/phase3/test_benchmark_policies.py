"""CPU-only checks for the matched and tuned 8-GPU server commands."""
import json

from benchmarks.run_vllm_compare import ALL_TARGETS, server_command
from dsv4_vllm.entrypoints.openai.launcher import build_parser


def test_paired_commands():
    for target in ALL_TARGETS:
        for policy in ("fixed3", "adaptive"):
            cmd = server_command(target, 8010, 29610, dspark_policy=policy,
                                 dsv4_prefill_tbo=False)
            spec = target.endswith("-dspark")
            if target.startswith("vllm-"):
                assert cmd[cmd.index("--max-num-batched-tokens") + 1] == "2048"
                assert ("--speculative-config" in cmd) == spec
                if spec:
                    config = json.loads(cmd[cmd.index("--speculative-config") + 1])
                    assert config == {"method": "dspark", "num_speculative_tokens": 3}
                continue
            args = build_parser().parse_args(cmd[3:])
            assert not args.enable_prefill_tbo and args.prefill_token_budget == 2048
            assert not args.enable_prefix_caching and args.dspark == spec
            if spec:
                assert args.dspark_tokens == 3
                assert args.adaptive_k == (policy == "adaptive")
                assert args.dspark_max_batch == (64 if args.adaptive_k else 128)


def test_configurable_waits():
    args = build_parser().parse_args([
        "model", "--dp-coalesce-ms", "0", "--dp-prefill-defer-steps", "0",
    ])
    assert args.dp_coalesce_ms == args.dp_prefill_defer_steps == 0
