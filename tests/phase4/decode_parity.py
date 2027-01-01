"""Shared prefill + one decode step for the Phase 4 parity checks."""

from dsv4_vllm.sampling_params import SamplingParams
from dsv4_vllm.v1.engine.core import EngineCore
from dsv4_vllm.v1.worker.gpu.worker import GPUWorker


def run_greedy_decode(worker: GPUWorker, batch_size: int) -> list[int]:
    """Use the current scheduler to allocate KV blocks and feed back prefill tokens."""
    cfg = worker.vllm_config
    runner = worker.model_runner
    assert runner is not None
    engine = EngineCore(cfg, worker, freeze_gc=False)
    try:
        req_ids = [str(i) for i in range(1, batch_size + 1)]
        for rid in req_ids:
            prompt = [(int(rid) * 37 + t * 13) % 10000 + 10 for t in range(4)]
            engine.add_request(
                rid, prompt, SamplingParams(max_tokens=2, temperature=0.0, ignore_eos=True)
            )
        # Capture used B rows without a profiling pass. Prefill now needs 4B.
        # Keep only addresses so the check cannot prolong a tensor's lifetime.
        def lse_addresses() -> dict[int, int]:
            addresses = {}
            for layer in runner.model.model.layers:
                lse = layer.self_attn.runner._out_lse
                assert lse is not None
                addresses[layer.layer_idx] = lse.data_ptr()
            return addresses

        captured_lse = lse_addresses() if cfg.compilation_config.use_cudagraph else None
        prefill, _ = engine.step()
        assert len(prefill) == batch_size
        if captured_lse is not None:
            assert lse_addresses() == captured_lse, "Prefill replaced a captured LSE buffer"

        before = runner.cudagraph.replays[batch_size]
        decoded, _ = engine.step()
        assert engine.active_count == 0
        if engine.has_work():  # Release finished requests on the worker.
            cleanup, _ = engine.step()
            assert not cleanup and not engine.has_work()
        replays = runner.cudagraph.replays[batch_size] - before
        assert replays == int(cfg.compilation_config.use_cudagraph)
        assert len(decoded) == batch_size and all(len(ids) == 1 for _, ids, _ in decoded)
        tokens = {rid: ids[0] for rid, ids, _ in decoded}
        return [tokens[rid] for rid in req_ids]
    finally:
        engine.close()
