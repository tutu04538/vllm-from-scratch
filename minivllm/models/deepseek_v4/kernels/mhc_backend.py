"""Select the DeepSeek V4 mHC implementation once per process."""

import os

BACKEND_NAME = os.environ.get("MINIVLLM_MHC_BACKEND", "triton")

if BACKEND_NAME == "triton":
    from .mhc_triton import bridge, head, post, pre
elif BACKEND_NAME == "tilelang":
    from .mhc import mhc_fused_post_pre_tilelang as bridge
    from .mhc import mhc_post_tilelang as post
    from .mhc import mhc_pre_tilelang as pre
    from .mhc_tiles import hc_head_fuse_tilelang as head
else:
    raise ValueError(f"Unsupported MINIVLLM_MHC_BACKEND: {BACKEND_NAME!r}")

__all__ = ["BACKEND_NAME", "bridge", "head", "post", "pre"]
