"""OpenAI-compatible FastAPI + Uvicorn + ZMQ IPC server mirroring `vllm/entrypoints/openai/`."""

from .api_server import create_app
from .protocol import ChatCompletionRequest, CompletionRequest, StreamOptions

__all__ = ["ChatCompletionRequest", "CompletionRequest", "StreamOptions", "create_app"]
