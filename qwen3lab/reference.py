"""基线实现（B0）：教科书式自回归解码。

特征（对照优化引擎逐条可查）：
1. 无 KV cache：每生成一个 token 都把整个前缀重新前向一次，注意力计算量 O(T²) 累积；
2. fp32 权重，FP32 GEMM（RTX 4060 上无 Tensor Core 加速，峰值仅 ~15 TFLOPS）；
3. Q/K/V 与 Gate/Up 各自独立 GEMM，权重分四次读；
4. 每步重算 RoPE 的三角函数表；
5. 手写注意力，显式 materialize [T, T] 分数矩阵，GQA 用 repeat 显式复制 KV。
"""

from __future__ import annotations

import math

import torch

from .config import Qwen3Config
from .loader import Weights
from .ops import attention_manual, linear, rms_norm, silu_mul


class NaiveModel:
    def __init__(self, cfg: Qwen3Config, w: Weights, device: str = "cpu"):
        self.cfg = cfg
        self.w = w
        self.device = torch.device(device)
        self.scale = 1.0 / math.sqrt(cfg.head_dim)

    def _rope(self, t: int) -> tuple[torch.Tensor, torch.Tensor]:
        """每步现算 RoPE 表（基线实现，不做缓存）。"""
        cfg = self.cfg
        inv_freq = 1.0 / (
            cfg.rope_theta
            ** (torch.arange(0, cfg.head_dim, 2, device=self.device).float() / cfg.head_dim)
        )
        pos = torch.arange(t, device=self.device, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos(), emb.sin()

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """ids: [B, T] → 最后位置的 logits [B, V]。"""
        cfg, w = self.cfg, self.w
        b, t = ids.shape
        cos, sin = self._rope(t)

        def rotate(x: torch.Tensor) -> torch.Tensor:
            half = x.shape[-1] // 2
            rot = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
            return x * cos[:, None, :] + rot * sin[:, None, :]

        x = w.embed[ids]
        for layer in w.layers:
            h = rms_norm(x, layer.input_norm, cfg.rms_norm_eps)
            q = linear(h, layer.wq).view(b, t, cfg.num_attention_heads, cfg.head_dim)
            k = linear(h, layer.wk).view(b, t, cfg.num_key_value_heads, cfg.head_dim)
            v = linear(h, layer.wv).view(b, t, cfg.num_key_value_heads, cfg.head_dim)
            # Qwen3 的 QK-Norm：对每个头在 head_dim 上做 RMSNorm，再做 RoPE
            q = rms_norm(q, layer.q_norm, cfg.rms_norm_eps)
            k = rms_norm(k, layer.k_norm, cfg.rms_norm_eps)
            q, k = rotate(q), rotate(k)
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            o = attention_manual(
                q, k, v, cfg.num_attention_heads // cfg.num_key_value_heads, self.scale
            )
            o = o.transpose(1, 2).reshape(b, t, cfg.q_dim)
            x = x + linear(o, layer.wo)

            h = rms_norm(x, layer.post_norm, cfg.rms_norm_eps)
            gate = linear(h, layer.wgate)
            up = linear(h, layer.wup)
            x = x + linear(silu_mul(gate, up), layer.wdown)

        x = rms_norm(x, w.final_norm, cfg.rms_norm_eps)
        head = w.lm_head if w.lm_head is not None else w.embed
        return linear(x[:, -1], head)

    @torch.inference_mode()
    def generate(
        self, prompt_ids: torch.Tensor, max_new_tokens: int, eos_id: int | None = None
    ) -> list[int]:
        ids = prompt_ids.to(self.device)
        out: list[int] = []
        for _ in range(max_new_tokens):
            logits = self.forward(ids)
            nxt = logits.argmax(dim=-1, keepdim=True)
            ids = torch.cat([ids, nxt], dim=1)
            out.append(int(nxt[0, 0]))
            if eos_id is not None and out[-1] == eos_id:
                break
        return out
