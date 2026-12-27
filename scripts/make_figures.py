"""由 results/bench_summary.csv 与 machine.json 生成报告用图。

产出：
    results/fig_throughput.png   各配置解码吞吐与相对基线的加速比
    results/fig_roofline.png     Roofline 图上标出各配置的实际工作点
    results/fig_memory.png       权重/峰值内存对比
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

CJK_CANDIDATES = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC"]


def setup_font() -> bool:
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in CJK_CANDIDATES:
        if name in installed:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            return True
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    return False


LABELS = {
    "B0_naive_fp32_cuda": "B0 基线\nfp32/无cache",
    "B1_kvcache_bf16": "B1\nKV-cache",
    "O1_fused_sdpa_bf16": "O1\n融合+注意力",
    "O2_int8w_bf16": "O2\n+INT8权重",
    "O3_batch4_sdpa_bf16": "O3\nbatch=4",
    "O3_batch8_sdpa_bf16": "O3\nbatch=8",
    "O4_cudagraph_bf16": "O4\nCUDA Graph",
    "O5_cudagraph_int8w": "O5\nGraph+INT8",
    "C1_fused_fp32_cpu": "C1\nCPU fp32",
    "C2_int8a8_cpu": "C2\nCPU W8A8",
}


def load_rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            if k in ("config", "device", "dtype", "quant", "attn", "roofline_bound"):
                continue
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


def fig_throughput(rows: list[dict], out: Path) -> None:
    gpu = [r for r in rows if r["device"] == "cuda"]
    cpu = [r for r in rows if r["device"] == "cpu"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, group, title in (
        (axes[0], gpu, "GPU (RTX 4060 Laptop, batch=1)"),
        (axes[1], cpu, "CPU (i7-14650HX, 16 线程, batch=1)"),
    ):
        names = [LABELS.get(r["config"], r["config"]) for r in group]
        vals = [r["decode_tok_s"] for r in group]
        base = vals[0] if vals else 1.0
        colors = ["#8c8c8c"] + ["#2f6fb2"] * (len(vals) - 1)
        bars = ax.bar(range(len(vals)), vals, color=colors)
        for i, (b, v) in enumerate(zip(bars, vals)):
            ax.text(b.get_x() + b.get_width() / 2, v * 1.02,
                    f"{v:.0f}\n({v / base:.1f}×)", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(names, fontsize=7, rotation=18, ha="right")
        ax.set_ylabel("解码吞吐 (tokens/s)")
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, max(vals) * 1.30 if vals else 1)
        ax.grid(axis="y", ls=":", alpha=0.5)
    fig.suptitle("解码吞吐与相对基线加速比", fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def roofline_curve(ax, peak_flops: float, bw: float, label: str, color: str) -> None:
    xs = [1e-2, 1e3]
    ys = [min(peak_flops, x * bw) for x in xs]
    ax.plot(xs, ys, color=color, lw=1.6, ls="--", label=label)


def fig_roofline(rows: list[dict], machine: dict, out: Path) -> None:
    gpu = machine.get("gpu", {})
    cpu = machine.get("cpu_measured", {})
    gpu_flops = gpu.get("bf16_tflops_8192", 100.0) * 1e12
    gpu_bw = gpu.get("mem_copy_gbs", 250.0) * 1e9
    cpu_flops = cpu.get("fp32_gflops_2048", 200.0) * 1e9
    cpu_bw = cpu.get("mem_copy_gbs", 40.0) * 1e9

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    roofline_curve(ax, gpu_flops, gpu_bw, "GPU 实测 Roofline (bf16/显存)", "#2f6fb2")
    roofline_curve(ax, cpu_flops, cpu_bw, "CPU 实测 Roofline (fp32/内存)", "#c0504d")
    for r in rows:
        ai = r["arithmetic_intensity"]
        perf = r["gflops_achieved"] * 1e9
        marker = "o" if r["device"] == "cuda" else "s"
        ax.scatter(ai, perf, s=46, marker=marker,
                   color="#2f6fb2" if r["device"] == "cuda" else "#c0504d")
        ax.annotate(r["config"].split("_")[0], (ai, perf), textcoords="offset points",
                    xytext=(4, 4), fontsize=7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("算术强度 (FLOP/Byte)")
    ax.set_ylabel("实测性能 (FLOP/s)")
    ax.set_title("解码阶段各配置在 Roofline 上的位置", fontsize=11)
    ax.grid(True, which="both", ls=":", alpha=0.4)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_memory(rows: list[dict], out: Path) -> None:
    gpu = [r for r in rows if r["device"] == "cuda"]
    names = [LABELS.get(r["config"], r["config"]) for r in gpu]
    weight = [r["weight_mb"] for r in gpu]
    peak = [r["peak_mem_mb"] for r in gpu]
    x = range(len(gpu))
    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    ax.bar([i - 0.2 for i in x], weight, width=0.4, label="权重静态占用", color="#4f81bd")
    ax.bar([i + 0.2 for i in x], peak, width=0.4, label="运行峰值占用", color="#9bbb59")
    for i, v in enumerate(weight):
        ax.text(i - 0.2, v + 20, f"{v:.0f}", ha="center", fontsize=7)
    for i, v in enumerate(peak):
        ax.text(i + 0.2, v + 20, f"{v:.0f}", ha="center", fontsize=7)
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, fontsize=7)
    ax.set_ylabel("显存/内存占用 (MB)")
    ax.set_title("权重静态占用与运行峰值占用", fontsize=11)
    ax.legend(fontsize=8)
    ax.grid(axis="y", ls=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main() -> int:
    res = Path("results")
    has_cjk = setup_font()
    if not has_cjk:
        print("警告：未找到中文字体，图中中文可能显示为方块")
    rows = load_rows(res / "bench_summary.csv")
    machine = json.loads((res / "machine.json").read_text(encoding="utf-8"))
    fig_throughput(rows, res / "fig_throughput.png")
    fig_roofline(rows, machine, res / "fig_roofline.png")
    fig_memory(rows, res / "fig_memory.png")
    print("已生成", ", ".join(str(p) for p in sorted(res.glob("fig_*.png"))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
