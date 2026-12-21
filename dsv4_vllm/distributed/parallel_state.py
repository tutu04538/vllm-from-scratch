"""Process group coordinators mirroring `vllm/distributed/parallel_state.py`.

Supports both:
- Production 8-GPU SM120 topology: TP4 x DP2 (each replica has 4 TP ranks) + EP8
  (all 8 ranks share the 256 routed experts, 32 experts per GPU).
- Single-GPU TP1 x DP1 x EP1 mode (`init_single_gpu_parallel`) for fast layer
  verification and MoE kernel microbenchmarking without torchrun.
"""

from __future__ import annotations

from datetime import timedelta

import torch
import torch.distributed as dist


class GroupCoordinator:
    """Wrapper over a PyTorch ProcessGroup, mirroring vLLM's `GroupCoordinator`."""

    def __init__(
        self,
        ranks: list[int],
        local_rank: int,
        global_rank: int,
        device_group: dist.ProcessGroup | None,
        cpu_group: dist.ProcessGroup | None = None,
        *,
        group_name: str = "",
        reduce_dtype: str = "bf16",
    ) -> None:
        self.ranks = list(ranks)
        self.world_size = len(self.ranks)
        self.rank = global_rank
        self.local_rank = local_rank
        self.rank_in_group = self.ranks.index(global_rank)
        self.first_rank = self.ranks[0]
        self.is_first_rank = self.rank_in_group == 0
        self.device_group = device_group
        self.cpu_group = cpu_group
        self.group_name = group_name
        self.reduce_dtype = reduce_dtype

    def all_reduce(self, tensor: torch.Tensor, *, reduce_dtype: str | None = None) -> torch.Tensor:
        if self.world_size == 1:
            return tensor
        dtype_mode = self.reduce_dtype if reduce_dtype is None else reduce_dtype
        if dtype_mode == "fp32" and tensor.dtype != torch.float32:
            buf = tensor.float().contiguous()
            dist.all_reduce(buf, group=self.device_group)
            return buf.to(tensor.dtype)
        buf = tensor.contiguous()
        dist.all_reduce(buf, group=self.device_group)
        return buf

    def all_gather_single(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.world_size == 1:
            return tensor.contiguous()
        local = tensor.contiguous()
        out = local.new_empty((self.world_size * local.size(0), *local.shape[1:]))
        dist.all_gather_single(out, local, group=self.device_group)
        return out

    def coalesced_all_gather(self, tensors: list[torch.Tensor]) -> list[torch.Tensor]:
        if self.world_size == 1:
            return [t.contiguous() for t in tensors]
        locals_ = [t.contiguous() for t in tensors]
        outputs = [
            t.new_empty((self.world_size * t.size(0), *t.shape[1:])) for t in locals_
        ]
        # Coalesced c10d collectives require a shared dtype; uint8 views preserve bits.
        with dist._coalescing_manager():
            for out, loc in zip(outputs, locals_):
                dist.all_gather_single(
                    out.view(torch.uint8), loc.view(torch.uint8), group=self.device_group
                )
        return outputs

    def reduce_scatter_single(
        self, tensor: torch.Tensor, *, reduce_dtype: str | None = None
    ) -> torch.Tensor:
        if self.world_size == 1:
            return tensor.contiguous()
        dtype_mode = self.reduce_dtype if reduce_dtype is None else reduce_dtype
        src = tensor.float() if (dtype_mode == "fp32" and tensor.dtype != torch.float32) else tensor
        chunk = src.size(0) // self.world_size
        out = src.new_empty((chunk, *src.shape[1:]))
        dist.reduce_scatter_single(out, src.contiguous(), group=self.device_group)
        return out.to(tensor.dtype)

    def broadcast(self, tensor: torch.Tensor, src: int = 0) -> torch.Tensor:
        if self.world_size == 1:
            return tensor
        dist.broadcast(tensor, src=self.ranks[src], group=self.device_group)
        return tensor

    # --- Sequence-Parallel (SP) token-row sharding helpers (mirrors vLLM TP SP) ---

    def _pad_rows(self, tensor: torch.Tensor) -> torch.Tensor:
        rem = tensor.size(0) % self.world_size
        if not rem:
            return tensor
        pad = tensor.new_zeros((self.world_size - rem, *tensor.shape[1:]))
        return torch.cat((tensor, pad), dim=0)

    def shard_tokens(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.world_size == 1:
            return tensor
        padded = self._pad_rows(tensor)
        chunk = padded.size(0) // self.world_size
        return padded.narrow(0, self.rank_in_group * chunk, chunk)

    def gather_tokens(self, tensor: torch.Tensor, total_rows: int) -> torch.Tensor:
        if self.world_size == 1:
            return tensor[:total_rows]
        return self.all_gather_single(tensor)[:total_rows]

    def gather_fp8_tokens(
        self,
        q_local: torch.Tensor,
        sf_local: torch.Tensor,
        total_rows: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Quant-Before-Comm single-collective FP8 all-gather (-49.6% PCIe traffic)."""
        if self.world_size == 1:
            if q_local.size(0) == total_rows:
                return q_local, sf_local
            return q_local[:total_rows], sf_local[:total_rows]
        from ..kernels.mhc_fp8_quant import pack_fp8_comm_triton, unpack_fp8_comm_triton

        packed_local = pack_fp8_comm_triton(q_local, sf_local)
        gathered = self.all_gather_single(packed_local)
        return unpack_fp8_comm_triton(gathered, total_rows, hidden_size=q_local.size(1))

    def reduce_scatter_tokens(
        self, tensor: torch.Tensor, *, reduce_dtype: str | None = None
    ) -> torch.Tensor:
        if self.world_size == 1:
            return tensor
        padded = self._pad_rows(tensor)
        return self.reduce_scatter_single(padded, reduce_dtype=reduce_dtype)

    def local_expert_range(self, total_experts: int) -> range:
        per_rank, rem = divmod(total_experts, self.world_size)
        if rem:
            raise ValueError(
                f"total_experts={total_experts} must divide evenly by ep_size={self.world_size}"
            )
        start = self.rank_in_group * per_rank
        return range(start, start + per_rank)

    def destroy(self) -> None:
        if self.device_group is not None and self.device_group is not dist.group.WORLD:
            dist.destroy_process_group(self.device_group)
            self.device_group = None
        if self.cpu_group is not None:
            dist.destroy_process_group(self.cpu_group)
            self.cpu_group = None


_WORLD: GroupCoordinator | None = None
_TP: GroupCoordinator | None = None
_DP: GroupCoordinator | None = None
_EP: GroupCoordinator | None = None
_SEQUENCE_PARALLEL: bool = True


def init_distributed_environment(
    world_size: int = -1,
    rank: int = -1,
    local_rank: int = 0,
    backend: str = "nccl",
    init_method: str | None = None,
    timeout_minutes: int = 10,
) -> GroupCoordinator:
    global _WORLD
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    if not dist.is_initialized():
        kwargs: dict = dict(
            backend=backend,
            world_size=world_size,
            rank=rank,
            device_id=device,
            timeout=timedelta(minutes=timeout_minutes),
        )
        if init_method is not None:
            kwargs["init_method"] = init_method
        dist.init_process_group(**kwargs)
    ws = dist.get_world_size()
    r = dist.get_rank()
    _WORLD = GroupCoordinator(
        ranks=list(range(ws)),
        local_rank=local_rank,
        global_rank=r,
        device_group=dist.group.WORLD,
        group_name="world",
    )
    return _WORLD


def initialize_model_parallel(
    tensor_model_parallel_size: int = 4,
    data_parallel_size: int = 2,
    *,
    enable_expert_parallel: bool = True,
    sequence_parallel: bool = True,
    tp_reduce_dtype: str = "bf16",
    ep_reduce_dtype: str = "bf16",
) -> None:
    global _TP, _DP, _EP, _SEQUENCE_PARALLEL
    assert _WORLD is not None, "Call init_distributed_environment() first"
    ws = _WORLD.world_size
    rank = _WORLD.rank
    local_rank = _WORLD.local_rank
    if tensor_model_parallel_size * data_parallel_size != ws:
        raise ValueError(
            f"TP({tensor_model_parallel_size}) * DP({data_parallel_size}) != world_size({ws})"
        )
    _SEQUENCE_PARALLEL = sequence_parallel and tensor_model_parallel_size > 1

    # Create TP groups: [0..tp-1], [tp..2*tp-1], ...
    my_tp_group = None
    my_tp_ranks: list[int] = []
    for dp_idx in range(data_parallel_size):
        ranks = list(
            range(
                dp_idx * tensor_model_parallel_size,
                (dp_idx + 1) * tensor_model_parallel_size,
            )
        )
        pg = dist.new_group(ranks=ranks) if tensor_model_parallel_size > 1 else None
        if rank in ranks:
            my_tp_group = pg
            my_tp_ranks = ranks
    _TP = GroupCoordinator(
        ranks=my_tp_ranks,
        local_rank=local_rank,
        global_rank=rank,
        device_group=my_tp_group,
        group_name="tp",
        reduce_dtype=tp_reduce_dtype,
    )

    # Create DP groups (matching TP shard index across replicas): [0, 4], [1, 5], ...
    # Mirror vLLM: create both device_group (NCCL) and cpu_group (Gloo) for fast
    # 2-rank DP padding/CG synchronization in `v1/worker/gpu/dp_utils.py`.
    my_dp_group = None
    my_dp_cpu_group = None
    my_dp_ranks: list[int] = []
    for tp_idx in range(tensor_model_parallel_size):
        ranks = [tp_idx + dp_idx * tensor_model_parallel_size for dp_idx in range(data_parallel_size)]
        pg = dist.new_group(ranks=ranks) if data_parallel_size > 1 else None
        cpu_pg = (
            dist.new_group(ranks=ranks, backend="gloo")
            if data_parallel_size > 1
            else None
        )
        if rank in ranks:
            my_dp_group = pg
            my_dp_cpu_group = cpu_pg
            my_dp_ranks = ranks
    _DP = GroupCoordinator(
        ranks=my_dp_ranks,
        local_rank=local_rank,
        global_rank=rank,
        device_group=my_dp_group,
        cpu_group=my_dp_cpu_group,
        group_name="dp",
    )

    # EP spans the entire world (EP8) when enable_expert_parallel=True.
    if enable_expert_parallel and ws > 1:
        _EP = GroupCoordinator(
            ranks=list(range(ws)),
            local_rank=local_rank,
            global_rank=rank,
            device_group=dist.group.WORLD,
            group_name="ep",
            reduce_dtype=ep_reduce_dtype,
        )
    else:
        _EP = GroupCoordinator(
            ranks=[rank],
            local_rank=local_rank,
            global_rank=rank,
            device_group=None,
            group_name="ep",
            reduce_dtype=ep_reduce_dtype,
        )


def init_single_gpu_parallel(
    local_rank: int = 0,
    *,
    tp_reduce_dtype: str = "bf16",
    ep_reduce_dtype: str = "bf16",
) -> None:
    """Initialize TP1 x DP1 x EP1 coordinators on one GPU without torch.distributed."""
    global _WORLD, _TP, _DP, _EP, _SEQUENCE_PARALLEL
    torch.cuda.set_device(local_rank)
    _SEQUENCE_PARALLEL = False
    _WORLD = GroupCoordinator([0], local_rank, 0, None, group_name="world")
    _TP = GroupCoordinator([0], local_rank, 0, None, group_name="tp", reduce_dtype=tp_reduce_dtype)
    _DP = GroupCoordinator([0], local_rank, 0, None, group_name="dp")
    _EP = GroupCoordinator([0], local_rank, 0, None, group_name="ep", reduce_dtype=ep_reduce_dtype)


def get_world_group() -> GroupCoordinator:
    assert _WORLD is not None, "Parallel state not initialized"
    return _WORLD


def get_tp_group() -> GroupCoordinator:
    assert _TP is not None, "Parallel state not initialized"
    return _TP


def get_dp_group() -> GroupCoordinator:
    assert _DP is not None, "Parallel state not initialized"
    return _DP


def get_ep_group() -> GroupCoordinator:
    assert _EP is not None, "Parallel state not initialized"
    return _EP


def get_tensor_model_parallel_world_size() -> int:
    return get_tp_group().world_size


def get_tensor_model_parallel_rank() -> int:
    return get_tp_group().rank_in_group


def is_sequence_parallel() -> bool:
    return _SEQUENCE_PARALLEL


def destroy_model_parallel() -> None:
    global _TP, _DP, _EP
    for g in (_TP, _DP):
        if g is not None:
            g.destroy()
    _TP = _DP = _EP = None


def destroy_distributed_environment() -> None:
    global _WORLD
    destroy_model_parallel()
    _WORLD = None
    if dist.is_initialized():
        dist.destroy_process_group()
