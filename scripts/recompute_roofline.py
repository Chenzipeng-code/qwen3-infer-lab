"""用实测算力/带宽（results/machine.json）重算 Roofline 列，避免重新跑时序测量。

用法：python scripts/recompute_roofline.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen3lab.config import Qwen3Config
from qwen3lab.roofline import (
    decode_bytes,
    decode_flops,
    prefill_flops,
    profile_from_json,
    roofline_point,
)

MODEL_CONFIG = Qwen3Config()  # Qwen3-0.6B 的官方结构参数


def main() -> int:
    res = Path("results")
    gpu, cpu = profile_from_json(str(res / "machine.json"))
    rows = list(csv.DictReader(open(res / "bench_summary.csv", encoding="utf-8")))
    for r in rows:
        batch = int(float(r["batch"]))
        seq_len = int(float(r["prompt_len"])) + int(float(r["decode_steps"])) // 2
        weight_bytes = float(r["weight_mb"]) * 2**20
        math_bytes = 4 if r["dtype"] == "float32" else 2
        machine = gpu if r["device"] == "cuda" else cpu
        flops = decode_flops(MODEL_CONFIG, seq_len, batch)
        nbytes = decode_bytes(MODEL_CONFIG, seq_len, weight_bytes, math_bytes, batch)
        rl = roofline_point(flops, nbytes, machine)
        step_ms = float(r["step_ms_median"])
        r["flops_per_step"] = flops
        r["gflops_achieved"] = flops / (step_ms / 1e3) / 1e9
        r["arithmetic_intensity"] = rl["arithmetic_intensity"]
        r["roofline_floor_ms"] = rl["floor_ms"]
        r["roofline_bound"] = rl["bound"]
        r["roofline_eff_pct"] = rl["floor_ms"] / step_ms * 100.0
        r["prefill_tflops"] = (
            prefill_flops(MODEL_CONFIG, int(float(r["prompt_len"])))
            / (float(r["ttft_ms"]) / 1e3)
            / 1e12
        )
    with open(res / "bench_summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"GPU 天花板: {gpu.peak_flops/1e12:.1f} TFLOPS / {gpu.peak_bw/1e9:.0f} GB/s")
    print(f"CPU 天花板: {cpu.peak_flops/1e9:.0f} GFLOPS / {cpu.peak_bw/1e9:.0f} GB/s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
