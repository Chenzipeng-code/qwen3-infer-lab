"""测量本机的实测峰值带宽与算力，为 Roofline 提供真实天花板（而非只看标称值）。

产出 results/machine.json
"""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen3lab.metrics import Stopwatch, sync


def _timed(device: torch.device, fn, warmup: int = 3, iters: int = 8) -> float:
    for _ in range(warmup):
        fn()
    sync(device)
    best = float("inf")
    for _ in range(iters):
        with Stopwatch(device) as sw:
            fn()
        best = min(best, sw.elapsed_ms())
    return best


def measure_gpu() -> dict:
    dev = torch.device("cuda")
    out: dict = {}
    # 显存带宽：大张量拷贝，读+写各 N 字节
    n = 128 * 1024 * 1024  # 128M 个 fp16 元素 = 256 MB
    a = torch.empty(n, dtype=torch.float16, device=dev)
    b = torch.empty_like(a)
    ms = _timed(dev, lambda: b.copy_(a))
    out["mem_copy_gbs"] = 2 * n * 2 / (ms / 1e3) / 1e9

    # fp16 Tensor Core 峰值：大 GEMM
    for size in (4096, 8192):
        x = torch.randn(size, size, dtype=torch.float16, device=dev)
        y = torch.randn(size, size, dtype=torch.float16, device=dev)
        ms = _timed(dev, lambda: torch.mm(x, y), iters=5)
        out[f"fp16_tflops_{size}"] = 2 * size**3 / (ms / 1e3) / 1e12
    # fp32 峰值
    x32 = torch.randn(4096, 4096, dtype=torch.float32, device=dev)
    y32 = torch.randn(4096, 4096, dtype=torch.float32, device=dev)
    ms = _timed(dev, lambda: torch.mm(x32, y32), iters=5)
    out["fp32_tflops_4096"] = 2 * 4096**3 / (ms / 1e3) / 1e12
    # bf16 峰值
    xb = x.bfloat16()
    yb = y.bfloat16()
    ms = _timed(dev, lambda: torch.mm(xb, yb), iters=5)
    out["bf16_tflops_8192"] = 2 * 8192**3 / (ms / 1e3) / 1e12
    out["name"] = torch.cuda.get_device_name(0)
    return out


def measure_cpu(threads: int = 16) -> dict:
    torch.set_num_threads(threads)
    dev = torch.device("cpu")
    out: dict = {"threads": threads}
    n = 64 * 1024 * 1024  # 64M fp32 = 256 MB
    a = torch.empty(n, dtype=torch.float32)
    b = torch.empty_like(a)
    ms = _timed(dev, lambda: b.copy_(a))
    out["mem_copy_gbs"] = 2 * n * 4 / (ms / 1e3) / 1e9

    x = torch.randn(2048, 2048)
    y = torch.randn(2048, 2048)
    ms = _timed(dev, lambda: torch.mm(x, y), iters=5)
    out["fp32_gflops_2048"] = 2 * 2048**3 / (ms / 1e3) / 1e9

    qx = torch.randint(-127, 127, (2048, 2048), dtype=torch.int8)
    qy = torch.randint(-127, 127, (2048, 2048), dtype=torch.int8)
    try:
        ms = _timed(dev, lambda: torch._int_mm(qx, qy), iters=5)
        out["int8_gops_2048"] = 2 * 2048**3 / (ms / 1e3) / 1e9
    except Exception as exc:  # 某些 CPU 不支持 VNNI 时会抛错
        out["int8_gops_2048"] = f"不可用: {exc}"

    # 解码真实形状的 GEMV：M=1, K=1024, N=3072（MLP 的 gate/up 投影）
    out["gemv_paths"] = measure_gemv_paths()
    return out


def measure_gemv_paths(threads: int = 16) -> dict:
    """对比同一层（1024→3072）在 CPU 上的四条 GEMV 路径，解释量化为何在 CPU 兑现不了算力。"""
    from qwen3lab.quant import (
        Int8DynamicLinear,
        linear_int8_weight,
        quantize_int8,
    )

    torch.set_num_threads(threads)
    k, n = 1024, 3072
    w = torch.randn(n, k) * 0.02
    x = torch.randn(1, k)
    xb = x.bfloat16()
    wq = quantize_int8(w)
    dyn = Int8DynamicLinear.from_weight(w)
    wq_bf = wq.q
    scale_bf = wq.scale.bfloat16()
    w_bf = wq.deq if wq.deq is not None else (wq.q.float() * wq.scale[:, None]).bfloat16()
    w_bf = w_bf.contiguous()

    def ms(fn, iters: int = 200) -> float:
        for _ in range(20):
            fn()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        return (time.perf_counter() - t0) / iters * 1e3

    res = {
        "shape": f"{k}->{n}, M=1",
        "fp32_linear_ms": ms(lambda: torch.nn.functional.linear(x, w)),
        "bf16_linear_ms": ms(lambda: torch.nn.functional.linear(xb, w_bf)),
        "int8_weight_dequant_ms": ms(lambda: linear_int8_weight(x, wq)),
        "int8_w8a8_int_mm_ms": ms(lambda: dyn(x)),
    }
    try:
        res["int8pack_bf16_ms"] = ms(
            lambda: torch._weight_int8pack_mm(xb, wq_bf, scale_bf)
        )
    except Exception as exc:
        res["int8pack_bf16_ms"] = f"不可用: {exc}"
    return res


def main() -> int:
    outdir = Path("results")
    outdir.mkdir(parents=True, exist_ok=True)
    report = {"platform": platform.platform(), "cpu": platform.processor()}
    if torch.cuda.is_available():
        report["gpu"] = measure_gpu()
    report["cpu_measured"] = measure_cpu()
    with open(outdir / "machine.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
