"""基础算子：RMSNorm、RoPE、分块线性层、注意力。

所有算子都用 torch 原语实现，保证 CPU / CUDA、fp32/bf16/fp16、int8 三条路径共用同一份
前向逻辑，便于做“同一测法”的对照实验。
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm：x / sqrt(mean(x^2)+eps) * w。

    优先使用 PyTorch 的融合实现（一次 kernel、内部 fp32 累加）；旧版本回退到逐算子版本。
    在 Windows/WDDM 上，每次 kernel 启动约 20 µs，融合实现能把每层 8 次启动压到 1 次。
    """
    if hasattr(F, "rms_norm"):
        return F.rms_norm(x, (x.shape[-1],), weight, eps)
    dtype = x.dtype
    xf = x.float()
    var = xf.pow(2).mean(-1, keepdim=True)
    return (xf * torch.rsqrt(var + eps)).to(dtype) * weight


def rope_tables(
    head_dim: int,
    max_len: int,
    theta: float,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """预计算 RoPE 的 cos/sin 表：[max_len, head_dim]。

    预计算把每个解码步的 exp/pow 三角运算变成一次查表，是“减少每步标量指令数”的
    典型优化；基线实现则在每个前向里重算。
    """
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    pos = torch.arange(max_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def apply_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """对 [B, H, T, D] 的 q/k 施加旋转位置编码。"""
    def rotate_half(t: torch.Tensor) -> torch.Tensor:
        half = t.shape[-1] // 2
        return torch.cat([-t[..., half:], t[..., :half]], dim=-1)

    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]
    return x * cos + rotate_half(x) * sin


def linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """y = x @ W^T（权重布局与 HF 一致：[out, in]）。"""
    return F.linear(x, weight)


def linear_chunked(
    x: torch.Tensor, weight: torch.Tensor, chunk: int = 256
) -> torch.Tensor:
    """按 token 维分块的线性层。

    分块的目的是让 [T, K] 的激活块与完整的 [N, K] 权重在 L2/共享内存里重复利用；
    在 CPU 上对大 T（prefill）能减少权重反复换入换出。
    """
    if x.shape[0] <= chunk:
        return F.linear(x, weight)
    out = torch.empty(
        (x.shape[0], weight.shape[0]), dtype=x.dtype, device=x.device
    )
    for start in range(0, x.shape[0], chunk):
        end = min(start + chunk, x.shape[0])
        out[start:end] = F.linear(x[start:end], weight)
    return out


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """GQA：把 KV 头复制到与 Q 头数一致。"""
    if n_rep == 1:
        return x
    b, kvh, t, d = x.shape
    return x[:, :, None].expand(b, kvh, n_rep, t, d).reshape(b, kvh * n_rep, t, d)


def attention_manual(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    n_rep: int,
    scale: float,
) -> torch.Tensor:
    """朴素注意力：显式 materialize [B, H, T, S] 的分数矩阵。"""
    k = repeat_kv(k, n_rep)
    v = repeat_kv(v, n_rep)
    scores = torch.matmul(q, k.transpose(-1, -2)) * scale
    if q.shape[-2] > 1:  # prefill：加因果掩码
        t, s = q.shape[-2], k.shape[-2]
        mask = torch.ones(t, s, dtype=torch.bool, device=q.device).tril(
            diagonal=s - t
        )
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, v)


def attention_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    n_rep: int,
    scale: float,
) -> torch.Tensor:
    """融合注意力：调用 PyTorch SDPA（CUDA 上落到 FlashAttention / mem-efficient kernel）。

    SDPA 不 materialize 分数矩阵，把访存从 O(T·S) 降到 O(T·D)，是解码阶段长上下文
    的关键优化；GQA 通过 enable_gqa 直接共享 KV 头，免去 repeat_kv 的显式拷贝。

    只支持本引擎实际使用的两种形状：prefill（q_len == kv_len，因果掩码）与
    decode（q_len == 1，无掩码，全量可见）。
    """
    ql, kl = q.shape[-2], k.shape[-2]
    if ql > 1 and ql != kl:
        raise ValueError("attention_sdpa 只支持 prefill(q_len==kv_len) 或 decode(q_len==1)")
    return F.scaled_dot_product_attention(
        q, k, v, scale=scale, is_causal=ql > 1, enable_gqa=n_rep > 1
    )


def silu_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """SwiGLU 激活：silu(gate) * up。"""
    return F.silu(gate) * up


def round_to_int8(x: torch.Tensor) -> torch.Tensor:
    return torch.clamp(torch.round(x), -127, 127).to(torch.int8)


def softmax_ref(scores: torch.Tensor) -> torch.Tensor:
    return torch.softmax(scores, dim=-1)


def check_finite(x: torch.Tensor) -> None:
    if not math.isfinite(float(x.float().abs().max())):
        raise FloatingPointError("出现非有限值，检查数值稳定性")
