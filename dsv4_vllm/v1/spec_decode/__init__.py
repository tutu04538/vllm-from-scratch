"""Speculative decoding package mirroring `vllm/v1/worker/gpu/spec_decode/`."""

from .dspark_model import DSparkDraftBlock, DSparkDraftModel
from .dspark_proposer import DSparkProposer, DSparkSpeculator

__all__ = ["DSparkDraftBlock", "DSparkDraftModel", "DSparkProposer", "DSparkSpeculator"]
