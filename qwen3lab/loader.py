"""权重加载：safetensors → 引擎内部的紧凑权重结构。"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass, field
from typing import List

import torch
from safetensors.torch import load_file

from .config import Qwen3Config


@dataclass
class LayerWeights:
    input_norm: torch.Tensor   # [H]
    post_norm: torch.Tensor    # [H]
    q_norm: torch.Tensor       # [D] Qwen3 特有的 per-head QK-Norm
    k_norm: torch.Tensor       # [D]
    wq: torch.Tensor           # [q_dim, H]
    wk: torch.Tensor           # [kv_dim, H]
    wv: torch.Tensor           # [kv_dim, H]
    wo: torch.Tensor           # [H, q_dim]
    wgate: torch.Tensor        # [I, H]
    wup: torch.Tensor          # [I, H]
    wdown: torch.Tensor        # [H, I]


@dataclass
class Weights:
    embed: torch.Tensor        # [V, H]
    final_norm: torch.Tensor   # [H]
    layers: List[LayerWeights] = field(default_factory=list)
    lm_head: torch.Tensor | None = None

    def linear_items(self):
        """遍历所有线性层权重，供量化与统计使用。"""
        for layer in self.layers:
            for name in ("wq", "wk", "wv", "wo", "wgate", "wup", "wdown"):
                yield layer, name, getattr(layer, name)

    def nbytes(self) -> int:
        total = self.embed.numel() * self.embed.element_size()
        total += self.final_norm.numel() * self.final_norm.element_size()
        for _, _, w in self.linear_items():
            total += w.numel() * w.element_size()
        if self.lm_head is not None:
            total += self.lm_head.numel() * self.lm_head.element_size()
        return total


def _cast(t: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    if t.dtype == dtype:
        return t.contiguous()
    # 经 fp32 中转，避免 bf16 → fp16 直接转换时的上溢
    return t.float().to(dtype).contiguous()


def load_weights(
    model_dir: str, dtype: torch.dtype = torch.float32, device: str = "cpu"
) -> tuple[Qwen3Config, Weights]:
    cfg = Qwen3Config.from_json(os.path.join(model_dir, "config.json"))
    shards = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
    if not shards:
        raise FileNotFoundError(f"{model_dir} 下没有找到 safetensors 权重")
    state: dict[str, torch.Tensor] = {}
    for path in shards:
        state.update(load_file(path, device="cpu"))

    embed = _cast(state["model.embed_tokens.weight"], dtype)
    final_norm = _cast(state["model.norm.weight"], dtype)
    lm_head = None
    if "lm_head.weight" in state and not cfg.tie_word_embeddings:
        lm_head = _cast(state["lm_head.weight"], dtype)

    layers: List[LayerWeights] = []
    for i in range(cfg.num_hidden_layers):
        p = f"model.layers.{i}."
        layers.append(
            LayerWeights(
                input_norm=_cast(state[p + "input_layernorm.weight"], dtype),
                post_norm=_cast(state[p + "post_attention_layernorm.weight"], dtype),
                q_norm=_cast(state[p + "self_attn.q_norm.weight"], dtype),
                k_norm=_cast(state[p + "self_attn.k_norm.weight"], dtype),
                wq=_cast(state[p + "self_attn.q_proj.weight"], dtype),
                wk=_cast(state[p + "self_attn.k_proj.weight"], dtype),
                wv=_cast(state[p + "self_attn.v_proj.weight"], dtype),
                wo=_cast(state[p + "self_attn.o_proj.weight"], dtype),
                wgate=_cast(state[p + "mlp.gate_proj.weight"], dtype),
                wup=_cast(state[p + "mlp.up_proj.weight"], dtype),
                wdown=_cast(state[p + "mlp.down_proj.weight"], dtype),
            )
        )

    w = Weights(embed=embed, final_norm=final_norm, layers=layers, lm_head=lm_head)
    if device != "cpu":
        w = to_device(w, device)
    return cfg, w


def to_device(w: Weights, device: str) -> Weights:
    w.embed = w.embed.to(device)
    w.final_norm = w.final_norm.to(device)
    if w.lm_head is not None:
        w.lm_head = w.lm_head.to(device)
    for layer in w.layers:
        for name in (
            "input_norm",
            "post_norm",
            "q_norm",
            "k_norm",
            "wq",
            "wk",
            "wv",
            "wo",
            "wgate",
            "wup",
            "wdown",
        ):
            setattr(layer, name, getattr(layer, name).to(device))
    return w


def load_tokenizer(model_dir: str):
    """仅用于把文本变成 token（分词不在本项目优化范围内）。"""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
