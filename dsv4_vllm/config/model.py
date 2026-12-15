"""ModelConfig mirroring `vllm/config/model.py` for DeepSeek-V4-Flash-0731."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ModelConfig:
    """Loaded HuggingFace config and model geometry for DeepSeek-V4."""

    model: str
    max_model_len: int = 9216
    served_model_name: str = "dsv4"
    hf_config: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.model_path = Path(self.model)
        if not self.hf_config:
            cfg_path = self.model_path / "config.json"
            if not cfg_path.exists():
                raise FileNotFoundError(f"Missing model config: {cfg_path}")
            self.hf_config = json.loads(cfg_path.read_text())
        if self.hf_config.get("model_type") != "deepseek_v4":
            raise ValueError(
                f"dsv4_vllm targets model_type='deepseek_v4', got {self.hf_config.get('model_type')!r}"
            )
        if self.max_model_len < 1:
            raise ValueError(f"max_model_len must be positive, got {self.max_model_len}")

    @property
    def hidden_size(self) -> int:
        return int(self.hf_config["hidden_size"])

    @property
    def num_hidden_layers(self) -> int:
        return int(self.hf_config["num_hidden_layers"])

    @property
    def num_attention_heads(self) -> int:
        return int(self.hf_config["num_attention_heads"])

    @property
    def head_dim(self) -> int:
        return int(self.hf_config["head_dim"])

    @property
    def o_groups(self) -> int:
        return int(self.hf_config["o_groups"])

    @property
    def o_lora_rank(self) -> int:
        return int(self.hf_config["o_lora_rank"])

    @property
    def q_lora_rank(self) -> int:
        return int(self.hf_config["q_lora_rank"])

    @property
    def vocab_size(self) -> int:
        return int(self.hf_config["vocab_size"])

    @property
    def bos_token_id(self) -> int:
        return int(self.hf_config.get("bos_token_id", 0))

    @property
    def eos_token_id(self) -> int:
        return int(self.hf_config.get("eos_token_id", 1))

    @property
    def rms_norm_eps(self) -> float:
        return float(self.hf_config["rms_norm_eps"])

    @property
    def hc_mult(self) -> int:
        return int(self.hf_config["hc_mult"])

    @property
    def hc_eps(self) -> float:
        return float(self.hf_config["hc_eps"])

    @property
    def hc_sinkhorn_iters(self) -> int:
        return int(self.hf_config["hc_sinkhorn_iters"])

    @property
    def n_routed_experts(self) -> int:
        return int(self.hf_config["n_routed_experts"])

    @property
    def num_experts_per_tok(self) -> int:
        return int(self.hf_config["num_experts_per_tok"])

    @property
    def moe_intermediate_size(self) -> int:
        return int(self.hf_config["moe_intermediate_size"])

    @property
    def routed_scaling_factor(self) -> float:
        return float(self.hf_config["routed_scaling_factor"])

    @property
    def swiglu_limit(self) -> float:
        return float(self.hf_config["swiglu_limit"])

    @property
    def compress_ratios(self) -> list[int]:
        return list(self.hf_config["compress_ratios"])
