"""权重量化：per-channel 对称 INT8 权重量化 + 两种 GEMM 路径。

- W8A16（weight-only）：权重存 INT8，计算前按行反量化回 fp16/bf16 再走矩阵乘。
  解码阶段 GEMM 退化成 GEMV（M=1），受显存/内存带宽限制，权重字节数减半即可直接
  换来接近 2× 的访存收益。
- W8A8（dynamic）：激活按 token 动态量化到 INT8，用整数点积累加（CPU 上走 VNNI
  指令，torch._int_mm），算力上限比 fp32 高数倍，是 CPU 侧的主要加速手段。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .ops import round_to_int8


@dataclass
class Int8Weight:
    """INT8 权重 + 每输出通道的对称量化尺度。"""

    q: torch.Tensor        # [out, in] int8
    scale: torch.Tensor    # [out] float32
    deq: torch.Tensor | None = None  # 可选：预先反量化后的浮点权重

    @property
    def nbytes(self) -> int:
        return self.q.numel() + self.scale.numel() * 4


def quantize_int8(w: torch.Tensor) -> Int8Weight:
    """按输出通道做对称量化：s = max|w_row| / 127。"""
    wf = w.detach().float()
    scale = wf.abs().amax(dim=1).clamp(min=1e-8) / 127.0
    q = round_to_int8(wf / scale[:, None])
    return Int8Weight(q=q.contiguous(), scale=scale)


def dequantize(qw: Int8Weight) -> torch.Tensor:
    return qw.q.float() * qw.scale[:, None]


def linear_int8_weight(x: torch.Tensor, qw: Int8Weight) -> torch.Tensor:
    """W8A16 动态反量化：每次调用把 INT8 权重转回激活精度再做 GEMM。

    显存占用减半，但每步多一次 cast（读 1 字节写 2 字节），因此只有在带宽受限的
    小 batch 解码里才划算。
    """
    return F.linear(x, qw.q.to(x.dtype)) * qw.scale.to(x.dtype)


def linear_int8_weight_cached(x: torch.Tensor, qw: Int8Weight) -> torch.Tensor:
    """W8A16 预反量化：权重以浮点形式常驻，只为对比其与动态反量化的差异。"""
    if qw.deq is None:
        raise ValueError("需要先调用 prepare_cached()")
    return F.linear(x, qw.deq.to(x.dtype))


def prepare_cached(qw: Int8Weight, dtype: torch.dtype) -> Int8Weight:
    qw.deq = dequantize(qw).to(dtype).contiguous()
    return qw


@dataclass
class Int8DynamicLinear:
    """CPU W8A8 动态量化线性层：权重转置为 [in, out] 以适配 torch._int_mm。"""

    q: torch.Tensor       # [in, out] int8, 转置后连续
    scale: torch.Tensor   # [out] float32

    @classmethod
    def from_weight(cls, w: torch.Tensor) -> "Int8DynamicLinear":
        qw = quantize_int8(w)
        return cls(q=qw.q.t().contiguous(), scale=qw.scale)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        x2 = x.reshape(-1, shape[-1]).float()
        # 按 token（行）动态量化激活
        x_scale = x2.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
        xq = round_to_int8(x2 / x_scale)
        acc = torch._int_mm(xq, self.q)                     # int32 累加
        out = acc.float() * x_scale * self.scale[None, :]
        return out.reshape(*shape[:-1], self.scale.numel())


def quant_stats(w: torch.Tensor, qw: Int8Weight) -> dict:
    """量化误差统计，写进报告的表里。"""
    ref = w.detach().float()
    deq = dequantize(qw)
    diff = (deq - ref).abs()
    return {
        "max_abs_err": float(diff.max()),
        "mean_abs_err": float(diff.mean()),
        "rel_l2_err": float(
            diff.norm() / ref.norm().clamp(min=1e-8)
        ),
        "bytes_fp16": w.numel() * 2,
        "bytes_int8": qw.nbytes,
    }
