"""Qwen3 模型结构配置（只取本引擎用到的字段）。

来源：Qwen/Qwen3-0.6B 的 config.json，Apache-2.0 许可。
"""

from __future__ import annotations

import json
from dataclasses import dataclass


@dataclass(frozen=True)
class Qwen3Config:
    hidden_size: int = 1024
    num_hidden_layers: int = 28
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 128
    intermediate_size: int = 3072
    vocab_size: int = 151936
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    tie_word_embeddings: bool = True
    max_position_embeddings: int = 40960
    eos_token_id: int = 151645

    @classmethod
    def from_json(cls, path: str) -> "Qwen3Config":
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        known = {k: raw[k] for k in cls.__dataclass_fields__ if k in raw}
        return cls(**known)

    @property
    def q_dim(self) -> int:
        """Q 投影总维数 = 头数 × 头维。"""
        return self.num_attention_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        """K/V 投影总维数（GQA：KV 头数少于 Q 头数）。"""
        return self.num_key_value_heads * self.head_dim

    def linear_params(self) -> int:
        """全部线性层参数量（不含词嵌入），用于 FLOPs / 字节数估算。"""
        h, i, q, kv, v = (
            self.hidden_size,
            self.intermediate_size,
            self.q_dim,
            self.kv_dim,
            self.vocab_size,
        )
        per_layer = h * q + 2 * h * kv + q * h + 3 * h * i + 2 * h
        return self.num_hidden_layers * per_layer + v * h

    def params(self) -> int:
        """参数量（词嵌入与 lm_head 共享，只计一次）。"""
        return self.linear_params() + self.vocab_size * self.hidden_size
