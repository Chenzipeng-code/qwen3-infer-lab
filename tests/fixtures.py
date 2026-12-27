"""构造极小规模的随机 Qwen3 结构，供 CPU 单元测试使用（不依赖模型下载）。"""

from __future__ import annotations

import torch

from qwen3lab.config import Qwen3Config
from qwen3lab.loader import LayerWeights, Weights

TINY = Qwen3Config(
    hidden_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    intermediate_size=128,
    vocab_size=256,
    rms_norm_eps=1e-6,
    rope_theta=1e4,
)


def make_weights(cfg: Qwen3Config = TINY, seed: int = 0, dtype=torch.float32) -> Weights:
    g = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return (torch.randn(*shape, generator=g) * 0.02).to(dtype)

    layers = [
        LayerWeights(
            input_norm=torch.ones(cfg.hidden_size, dtype=dtype),
            post_norm=torch.ones(cfg.hidden_size, dtype=dtype),
            q_norm=torch.ones(cfg.head_dim, dtype=dtype),
            k_norm=torch.ones(cfg.head_dim, dtype=dtype),
            wq=rand(cfg.q_dim, cfg.hidden_size),
            wk=rand(cfg.kv_dim, cfg.hidden_size),
            wv=rand(cfg.kv_dim, cfg.hidden_size),
            wo=rand(cfg.hidden_size, cfg.q_dim),
            wgate=rand(cfg.intermediate_size, cfg.hidden_size),
            wup=rand(cfg.intermediate_size, cfg.hidden_size),
            wdown=rand(cfg.hidden_size, cfg.intermediate_size),
        )
        for _ in range(cfg.num_hidden_layers)
    ]
    return Weights(
        embed=rand(cfg.vocab_size, cfg.hidden_size),
        final_norm=torch.ones(cfg.hidden_size, dtype=dtype),
        layers=layers,
    )
