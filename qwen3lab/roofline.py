"""Roofline 性能模型：把每个解码步的浮点运算量与访存量折算成理论上限。

模型假设（与实现一一对应，便于验证）：
- 线性层：每参数 2 FLOP（一次乘加），权重只读一次；
- 注意力：解码时 Q 长度 1，分数矩阵与加权各需 2·T·q_dim FLOP，prefill 时再乘 Q 长度；
- 访存：解码每步必须读完整个权重矩阵；KV cache 每步读 2·L·T·kv_dim 个元素；
- 激活与中间张量按解析式计算（项数少、权重主导，取一阶近似）。
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import Qwen3Config


@dataclass(frozen=True)
class MachineProfile:
    """机器算力/带宽标称值（单位：FLOP/s、Byte/s）。"""

    name: str
    peak_flops: float
    peak_bw: float
    note: str = ""

    @property
    def ridge_point(self) -> float:
        """脊点：算术强度高于此值受算力限制，低于则受带宽限制。"""
        return self.peak_flops / self.peak_bw


RTX4060_LAPTOP = MachineProfile(
    name="RTX 4060 Laptop (AD107)",
    peak_flops=121.0e12,  # fp16 Tensor Core 稠密值（不含稀疏）
    peak_bw=256.0e9,      # 128-bit GDDR6 @ 16 Gbps
    note="标称值：FP16 TC 约 121 TFLOPS，显存带宽 256 GB/s",
)

I7_14650HX = MachineProfile(
    name="i7-14650HX (Raptor Lake-HX)",
    peak_flops=0.9e12,    # 8P+8E，AVX2 fp32 FMA ≈ 0.9 TFLOPS
    peak_bw=60.0e9,       # 双通道 DDR5-5600 约 89.6 GB/s 理论，实测取 60 GB/s
    note="标称值：AVX2 fp32 约 0.9 TFLOPS，DDR5-5600 双通道约 60 GB/s 实测",
)


def decode_flops(cfg: Qwen3Config, seq_len: int, batch: int = 1) -> float:
    """单步解码（每 token）的 FLOPs。"""
    linear = 2.0 * cfg.linear_params()
    attn = 4.0 * cfg.num_hidden_layers * seq_len * cfg.q_dim
    return (linear + attn) * batch


def decode_bytes(
    cfg: Qwen3Config,
    seq_len: int,
    weight_bytes: float,
    math_bytes: int,
    batch: int = 1,
) -> float:
    """单步解码的访存字节数：权重全读 + KV cache 全读 + 少量激活。"""
    kv = 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * cfg.head_dim
    kv_bytes = kv * seq_len * math_bytes * batch
    act = (cfg.hidden_size * 4 + 3 * cfg.intermediate_size) * math_bytes * batch
    return weight_bytes + kv_bytes + act


def prefill_flops(cfg: Qwen3Config, seq_len: int, batch: int = 1) -> float:
    """prefill 整段前缀的 FLOPs（含因果掩码带来的约 1/2 注意力开销）。"""
    linear = 2.0 * seq_len * cfg.linear_params()
    attn = 2.0 * cfg.num_hidden_layers * seq_len * seq_len * cfg.q_dim
    return (linear + attn) * batch


def prefill_bytes(
    cfg: Qwen3Config,
    seq_len: int,
    weight_bytes: float,
    math_bytes: int,
    batch: int = 1,
) -> float:
    """prefill 访存：权重一次 + 激活矩阵按层流式过一遍（取 L2 命中后的等效值）。"""
    act_per_token = (
        cfg.hidden_size + 2 * cfg.q_dim + 2 * cfg.kv_dim + 2 * cfg.intermediate_size
    )
    act = cfg.num_hidden_layers * act_per_token * seq_len * math_bytes * batch
    return weight_bytes + act


def roofline_point(
    flops: float, nbytes: float, machine: MachineProfile
) -> dict:
    """给定一步的 FLOPs 与字节数，算出算术强度、理论上界与实际可达性判断。"""
    ai = flops / nbytes if nbytes else float("inf")
    compute_s = flops / machine.peak_flops
    mem_s = nbytes / machine.peak_bw
    return {
        "arithmetic_intensity": ai,
        "compute_bound_ms": compute_s * 1e3,
        "memory_bound_ms": mem_s * 1e3,
        "floor_ms": max(compute_s, mem_s) * 1e3,
        "bound": "compute" if compute_s > mem_s else "memory",
        "ridge_point": machine.ridge_point,
    }


def efficiency(actual_ms: float, floor_ms: float) -> float:
    """实际耗时相对理论下界的达成率（越高说明越接近硬件上限）。"""
    return floor_ms / actual_ms if actual_ms > 0 else 0.0


def profile_from_json(path: str) -> tuple[MachineProfile, MachineProfile]:
    """用 measure_machine.py 的实测量替换标称值，返回 (GPU, CPU) 两个 Roofline 天花板。"""
    import json

    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    gpu = raw.get("gpu", {})
    cpu = raw.get("cpu_measured", {})
    gpu_profile = MachineProfile(
        name=gpu.get("name", "GPU"),
        peak_flops=float(gpu.get("bf16_tflops_8192", 26.0)) * 1e12,
        peak_bw=float(gpu.get("mem_copy_gbs", 194.0)) * 1e9,
        note="实测：bf16 GEMM 峰值 / 显存拷贝带宽",
    )
    cpu_profile = MachineProfile(
        name=raw.get("cpu", "CPU"),
        peak_flops=float(cpu.get("fp32_gflops_2048", 600.0)) * 1e9,
        peak_bw=float(cpu.get("mem_copy_gbs", 30.0)) * 1e9,
        note="实测：fp32 GEMM 峰值 / 内存拷贝带宽",
    )
    return gpu_profile, cpu_profile
