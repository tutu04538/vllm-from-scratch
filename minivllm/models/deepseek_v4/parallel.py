"""TP attention and shared expert groups, and world-wide AgRs expert parallelism."""

import os
import time
from dataclasses import dataclass

import torch
import torch.distributed as dist


DEFAULT_REDUCE_DTYPE = "bf16"


@dataclass
class LayerParallel:
    rank: int
    tp: int
    world: int
    group: object
    fp32_reduce: bool = False
    sequence_parallel: bool = False
    ep_reduce_dtype: str = DEFAULT_REDUCE_DTYPE
    tp_reduce_dtype: str = DEFAULT_REDUCE_DTYPE

    def __post_init__(self):
        if (self.tp, self.world) != (4, 8) or not 0 <= self.rank < self.world:
            raise ValueError("expected TP4 x DP2 with EP8")
        if self.group is None:
            raise ValueError("distributed layer requires a TP process group")
        if self.ep_reduce_dtype not in {"fp32", "bf16"}:
            raise ValueError("EP reduce dtype must be fp32 or bf16")
        if self.tp_reduce_dtype not in {"fp32", "bf16"}:
            raise ValueError("TP reduce dtype must be fp32 or bf16")

    @classmethod
    def eight_gpu(
        cls,
        *,
        sequence_parallel: bool | None = None,
        ep_reduce_dtype=DEFAULT_REDUCE_DTYPE,
        tp_reduce_dtype=DEFAULT_REDUCE_DTYPE,
    ):
        if sequence_parallel is None:
            sequence_parallel = os.environ.get("MINIVLLM_SEQUENCE_PARALLEL", "1") != "0"
        if dist.get_world_size() != 8:
            raise ValueError("expected two TP4 groups and eight EP ranks")
        rank = dist.get_rank()
        device = torch.cuda.current_device()
        placement = [None] * 8
        dist.all_gather_object(
            placement,
            (os.uname().nodename, str(torch.cuda.get_device_properties(device).uuid)),
        )
        if len(set(placement)) != 8 or len({host for host, _ in placement}) != 1:
            raise ValueError(f"expected eight distinct GPUs on one host: {placement}")
        groups = [dist.new_group(list(range(start, start + 4))) for start in (0, 4)]
        return cls(
            rank,
            4,
            8,
            groups[rank // 4],
            sequence_parallel=sequence_parallel,
            ep_reduce_dtype=ep_reduce_dtype,
            tp_reduce_dtype=tp_reduce_dtype,
        )

    @property
    def shard(self):
        return self.rank % self.tp

    @property
    def replica(self):
        return self.rank // self.tp

    def experts(self, count):
        if count % self.world:
            raise ValueError("expert count must divide across ranks")
        width = count // self.world
        return range(self.rank * width, (self.rank + 1) * width)

    def sum_tp(self, x):
        if self.fp32_reduce and x.dtype in (torch.bfloat16, torch.float16):
            partial = x.float()
            dist.all_reduce(partial, group=self.group)
            return partial.to(x.dtype)
        dist.all_reduce(x, group=self.group)
        return x

    def pad_tokens(self, x):
        padding = -len(x) % self.tp
        if padding:
            x = torch.cat((x, x.new_zeros((padding, *x.shape[1:]))))
        return x

    def shard_tokens(self, x):
        padded = self.pad_tokens(x)
        rows = len(padded) // self.tp
        return padded.narrow(0, self.shard * rows, rows)

    def gather_tokens(self, x, rows):
        gathered = x.new_empty((len(x) * self.tp, *x.shape[1:]))
        dist.all_gather_single(gathered, x, group=self.group)
        return gathered[:rows]

    def reduce_scatter_tokens(self, x):
        partial = self.pad_tokens(x.float() if self.fp32_reduce else x)
        shard = partial.new_empty((len(partial) // self.tp, *x.shape[1:]))
        dist.reduce_scatter_single(shard, partial, group=self.group)
        return shard.to(x.dtype)
