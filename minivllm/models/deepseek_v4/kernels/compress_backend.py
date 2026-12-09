"""Select main-attention compressor once before model initialization."""
import os

BACKEND_NAME = os.environ.get("MINIVLLM_COMPRESS_BACKEND", "cute")
if BACKEND_NAME == "cute":
    from .compress_cute import compress_norm_rope_store_cutedsl as compress
elif BACKEND_NAME == "triton":
    from .compress_main_triton import compress_norm_rope_store_triton_main as compress
else:
    raise ValueError(f"Unsupported MINIVLLM_COMPRESS_BACKEND: {BACKEND_NAME!r}")
