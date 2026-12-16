"""VocabParallelEmbedding & ParallelLMHead mirroring `vllm/model_executor/layers/vocab_parallel_embedding.py`."""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from ...distributed.parallel_state import get_tp_group, is_sequence_parallel


class VocabParallelEmbedding(nn.Module):
    """Vocabulary-sharded embedding across TP ranks with optional SP reduce-scatter."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        tp = get_tp_group()
        self.tp_size = tp.world_size
        self.tp_rank = tp.rank_in_group
        shard_size, rem = divmod(num_embeddings, self.tp_size)
        if rem:
            raise ValueError(
                f"vocab_size={num_embeddings} must divide evenly by tp_size={self.tp_size}"
            )
        self.num_embeddings = num_embeddings
        self.shard_size = shard_size
        self.vocab_start_index = self.tp_rank * shard_size
        self.weight = nn.Parameter(
            torch.empty((shard_size, embedding_dim), device=device, dtype=dtype),
            requires_grad=False,
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        tp = get_tp_group()
        local_ids = input_ids.long() - self.vocab_start_index
        own_mask = (local_ids >= 0) & (local_ids < self.shard_size)
        out = F.embedding(local_ids.clamp(0, self.shard_size - 1), self.weight)
        out = out * own_mask.unsqueeze(-1)
        if is_sequence_parallel():
            return tp.reduce_scatter_tokens(out)
        return tp.all_reduce(out)


class ParallelLMHead(nn.Module):
    """Vocabulary-sharded LM head supporting both full logits gather and fast TP greedy."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        tp = get_tp_group()
        self.tp_size = tp.world_size
        self.tp_rank = tp.rank_in_group
        shard_size, rem = divmod(num_embeddings, self.tp_size)
        if rem:
            raise ValueError(
                f"vocab_size={num_embeddings} must divide evenly by tp_size={self.tp_size}"
            )
        self.num_embeddings = num_embeddings
        self.shard_size = shard_size
        self.weight = nn.Parameter(
            torch.empty((shard_size, embedding_dim), device=device, dtype=dtype),
            requires_grad=False,
        )

    def gather_from_shard(self, local_logits: torch.Tensor) -> torch.Tensor:
        """Gather precomputed sharded logits `[rows, shard]` into full FP32 `[rows, vocab]`."""
        tp = get_tp_group()
        if tp.world_size == 1:
            return local_logits.float()
        gathered = tp.all_gather_single(local_logits)
        rows = local_logits.size(0)
        return gathered.view(tp.world_size, rows, -1).transpose(0, 1).reshape(rows, -1).float()

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Return full FP32 logits [rows, vocab_size] gathered across TP ranks."""
        return self.gather_from_shard(F.linear(hidden_states, self.weight))

    def greedy(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Fast TP-parallel argmax (gathers only [tp, 2, rows] scalars, CUDA-Graph safe)."""
        return self.greedy_from_shard(F.linear(hidden_states, self.weight))

    def greedy_from_shard(self, local_logits: torch.Tensor) -> torch.Tensor:
        tp = get_tp_group()
        scores, local_ids = local_logits.max(dim=1)
        if tp.world_size == 1:
            return local_ids
        scores_and_ids = torch.stack((scores.float(), local_ids.float()))
        gathered = scores_and_ids.new_empty((tp.world_size, *scores_and_ids.shape))
        dist.all_gather_single(
            gathered.flatten(0, 1), scores_and_ids, group=tp.device_group
        )
        winner = gathered[:, 0].argmax(dim=0)
        chosen = gathered[:, 1].long().gather(0, winner.unsqueeze(0)).squeeze(0)
        return winner * self.shard_size + chosen
