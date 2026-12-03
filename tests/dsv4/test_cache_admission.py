"""A preempted request must fit its known history before taking a new chunk."""

from minivllm.config import CacheConfig
from minivllm.core.kv_cache_manager import KVCacheManager
from minivllm.request import Request
from minivllm.sampling_params import SamplingParams


def test_full_history_admission_is_atomic_and_only_allocates_one_chunk():
    cache = KVCacheManager(
        CacheConfig(block_size=4, num_gpu_blocks=5),
        max_model_len=16,
        reserve_null_block=True,
    )
    other = Request("other", [1] * 8, SamplingParams(max_tokens=4))
    assert cache.allocate_slots(other, 8) is not None
    resumed = Request("resumed", [2] * 4, SamplingParams(max_tokens=16))
    for token in range(6):
        resumed.append_output_token_ids(token)
    assert resumed.num_tokens == 10 and cache.num_free_blocks() == 2
    assert cache.allocate_slots(resumed, 4, full_sequence_must_fit=True) is None
    assert cache.num_free_blocks() == 2 and len(cache.get_blocks("resumed")) == 0
    cache.free(other)
    assert len(cache.allocate_slots(resumed, 4, full_sequence_must_fit=True)) == 1
    assert cache.num_free_blocks() == 3
