"""Manifold-Constrained Hyper-Connections (mHC) layer for DeepSeek-V4.

Mirrors vLLM's DeepSeek-V4 hyper-connection calls in
`vllm/models/deepseek_v4/nvidia/model.py`, supporting selectable `triton` and
`tilelang` kernel backends via `KernelConfig.mhc_backend`.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ...kernels import mhc_triton


def _resolve_mhc_ops(backend: str):
    if backend == "triton":
        return mhc_triton.pre, mhc_triton.bridge, mhc_triton.post, mhc_triton.head
    if backend == "tilelang":
        from ...kernels import mhc_tilelang, mhc_tiles

        return (
            mhc_tilelang.mhc_pre_tilelang,
            mhc_tilelang.mhc_fused_post_pre_tilelang,
            mhc_tilelang.mhc_post_tilelang,
            mhc_tiles.hc_head_fuse_tilelang,
        )
    raise ValueError(f"Unsupported mhc_backend: {backend!r}")


class HyperConnectionLayer(nn.Module):
    """Per-sublayer (attn or ffn) mHC parameters + fused RMSNorm."""

    def __init__(
        self,
        hidden_size: int,
        hc_mult: int,
        rms_norm_eps: float,
        hc_eps: float,
        sinkhorn_iters: int,
        *,
        backend: str = "triton",
        hc_post_alpha: float = 2.0,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.hc_mult = hc_mult
        self.rms_norm_eps = rms_norm_eps
        self.hc_eps = hc_eps
        self.sinkhorn_iters = sinkhorn_iters
        self.hc_post_alpha = hc_post_alpha
        self.backend = backend
        self._pre_fn, self._bridge_fn, self._post_fn, _ = _resolve_mhc_ops(backend)

        self.hc_fn: torch.Tensor | None = None
        self.hc_scale: torch.Tensor | None = None
        self.hc_base: torch.Tensor | None = None
        self.norm_weight: torch.Tensor | None = None

    def load_tensors(
        self,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        norm_weight: torch.Tensor,
    ) -> None:
        self.hc_fn = hc_fn
        self.hc_scale = hc_scale
        self.hc_base = hc_base
        self.norm_weight = norm_weight

    def pre(self, residual: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.hc_fn is not None
        return self._pre_fn(
            residual,
            self.hc_fn,
            self.hc_scale,
            self.hc_base,
            self.rms_norm_eps,
            self.hc_eps,
            self.hc_eps,
            self.hc_post_alpha,
            self.sinkhorn_iters,
            norm_weight=self.norm_weight,
            norm_eps=self.rms_norm_eps,
        )

    def bridge(
        self,
        branch_out: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        mix: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.hc_fn is not None
        return self._bridge_fn(
            branch_out,
            residual,
            post,
            mix,
            self.hc_fn,
            self.hc_scale,
            self.hc_base,
            self.rms_norm_eps,
            self.hc_eps,
            self.hc_eps,
            self.hc_post_alpha,
            self.sinkhorn_iters,
            n_splits=1,
            tile_n=1,
            norm_weight=self.norm_weight,
            norm_eps=self.rms_norm_eps,
        )

    def pre_with_fp8(
        self, residual: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        assert self.hc_fn is not None and self.norm_weight is not None
        if self.backend == "triton":
            from ...kernels.mhc_fp8_quant import pre_with_fp8

            return pre_with_fp8(
                residual,
                self.hc_fn,
                self.hc_scale,
                self.hc_base,
                self.rms_norm_eps,
                self.hc_eps,
                self.hc_eps,
                self.hc_post_alpha,
                self.sinkhorn_iters,
                norm_weight=self.norm_weight,
                norm_eps=self.rms_norm_eps,
            )
        from ...kernels.fp8 import activate

        post, mix, x = self.pre(residual)
        return post, mix, x, activate(x)

    def bridge_with_fp8(
        self,
        branch_out: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        mix: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor],
    ]:
        assert self.hc_fn is not None and self.norm_weight is not None
        if self.backend == "triton":
            from ...kernels.mhc_fp8_quant import bridge_with_fp8

            return bridge_with_fp8(
                branch_out,
                residual,
                post,
                mix,
                self.hc_fn,
                self.hc_scale,
                self.hc_base,
                self.rms_norm_eps,
                self.hc_eps,
                self.hc_eps,
                self.hc_post_alpha,
                self.sinkhorn_iters,
                norm_weight=self.norm_weight,
                norm_eps=self.rms_norm_eps,
            )
        from ...kernels.fp8 import activate

        res, p, m, x = self.bridge(branch_out, residual, post, mix)
        return res, p, m, x, activate(x)

    def post(
        self,
        branch_out: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        mix: torch.Tensor,
    ) -> torch.Tensor:
        return self._post_fn(branch_out, residual, post, mix)


def apply_hc_head(
    hidden: torch.Tensor,
    hc_head_fn: torch.Tensor,
    hc_head_scale: torch.Tensor,
    hc_head_base: torch.Tensor,
    out: torch.Tensor,
    rms_norm_eps: float,
    hc_eps: float,
    hc_mult: int,
    *,
    backend: str = "triton",
) -> torch.Tensor:
    _, _, _, head_fn = _resolve_mhc_ops(backend)
    head_fn(
        hidden,
        hc_head_fn,
        hc_head_scale,
        hc_head_base,
        out,
        out.size(1),
        rms_norm_eps,
        hc_eps,
        hc_mult,
    )
    return out
