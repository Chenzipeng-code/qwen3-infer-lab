"""测量工具：统一计时口径、峰值显存/内存统计。"""

from __future__ import annotations

import os
import statistics
import time
from contextlib import contextmanager

import torch


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class Stopwatch:
    """CUDA 上使用 cudaEvent 计时，CPU 上使用 perf_counter。"""

    def __init__(self, device: torch.device):
        self.device = device
        if device.type == "cuda":
            self.start_evt = torch.cuda.Event(enable_timing=True)
            self.end_evt = torch.cuda.Event(enable_timing=True)
            self.t0 = None
        else:
            self.t0 = 0.0

    def __enter__(self) -> "Stopwatch":
        if self.device.type == "cuda":
            sync(self.device)
            self.start_evt.record()
        else:
            self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        if self.device.type == "cuda":
            self.end_evt.record()
            sync(self.device)
        else:
            self.ms = (time.perf_counter() - self.t0) * 1000.0

    def elapsed_ms(self) -> float:
        if self.device.type == "cuda":
            return float(self.start_evt.elapsed_time(self.end_evt))
        return self.ms


@contextmanager
def peak_memory(device: torch.device):
    """统计代码块内的峰值显存增量（MB）。"""
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        base = torch.cuda.memory_allocated(device)
        yield
        peak = torch.cuda.max_memory_allocated(device)
        print(f"[peak] cuda peak - base = {(peak - base) / 2**20:.1f} MiB")
    else:
        import psutil

        proc = psutil.Process(os.getpid())
        base = proc.memory_info().rss
        yield
        peak = proc.memory_info().rss
        print(f"[peak] rss delta = {(peak - base) / 2**20:.1f} MiB")


def cuda_peak_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / 2**20
    return 0.0


def rss_mb() -> float:
    import psutil

    return psutil.Process(os.getpid()).memory_info().rss / 2**20


def summarize(samples: list[float]) -> dict:
    """返回中位数 / 均值 / 最小 / 最大 / 变异系数，报告里只用中位数并给出波动。"""
    if not samples:
        return {}
    mean = statistics.fmean(samples)
    sd = statistics.pstdev(samples) if len(samples) > 1 else 0.0
    return {
        "median": statistics.median(samples),
        "mean": mean,
        "min": min(samples),
        "max": max(samples),
        "cv_pct": (sd / mean * 100.0) if mean else 0.0,
        "n": len(samples),
    }
