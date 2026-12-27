"""统一测法的基准测试：对每个配置测量 TTFT、解码吞吐、峰值内存，并给出 Roofline 对照。

产出：
    results/bench_raw.csv       每次重复的原始测量
    results/bench_summary.csv   每个配置的中位数汇总
    results/bench.json          含机器信息与 Roofline 折算
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import platform
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen3lab.config import Qwen3Config
from qwen3lab.engine import Qwen3Engine
from qwen3lab.loader import load_tokenizer, load_weights
from qwen3lab.metrics import Stopwatch, rss_mb, summarize
from qwen3lab.prompts import BENCH_PROMPT
from qwen3lab.reference import NaiveModel
from qwen3lab.roofline import (
    I7_14650HX,
    RTX4060_LAPTOP,
    decode_bytes,
    decode_flops,
    prefill_flops,
    profile_from_json,
    roofline_point,
)

DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}

CONFIGS = [
    # 基线：教科书式实现（无 KV-cache、fp32、未融合、手写注意力）
    dict(name="B0_naive_fp32_cuda", kind="naive", device="cuda", dtype="float32"),
    # B1：仅加 KV-cache 与半精度权重，其余保持朴素（未融合、手写注意力）
    dict(name="B1_kvcache_bf16", kind="engine", device="cuda", dtype="bfloat16",
         fused=False, attn="manual", quant="none"),
    # O1：KV-cache + 算子融合 + SDPA + RoPE 查表
    dict(name="O1_fused_sdpa_bf16", kind="engine", device="cuda", dtype="bfloat16",
         fused=True, attn="auto", quant="none"),
    # O2：在 O1 基础上叠加 INT8 权重量化（W8A16）
    dict(name="O2_int8w_bf16", kind="engine", device="cuda", dtype="bfloat16",
         fused=True, attn="auto", quant="int8w"),
    # O3：批量解码（连续批处理），验证吞吐随 batch 的摊薄效应
    dict(name="O3_batch4_sdpa_bf16", kind="engine", device="cuda", dtype="bfloat16",
         fused=True, attn="auto", quant="none", batch=4),
    dict(name="O3_batch8_sdpa_bf16", kind="engine", device="cuda", dtype="bfloat16",
         fused=True, attn="auto", quant="none", batch=8),
    # O4/O5：把解码步固化成 CUDA Graph（只在 batch=1 时有意义）
    dict(name="O4_cudagraph_bf16", kind="engine", device="cuda", dtype="bfloat16",
         fused=True, attn="auto", quant="none", graph=True),
    dict(name="O5_cudagraph_int8w", kind="engine", device="cuda", dtype="bfloat16",
         fused=True, attn="auto", quant="int8w", graph=True),
    # CPU 侧对照：fp32 引擎 vs W8A8 动态量化
    dict(name="C1_fused_fp32_cpu", kind="engine", device="cpu", dtype="float32",
         fused=True, attn="manual", quant="none", threads=16),
    dict(name="C2_int8a8_cpu", kind="engine", device="cpu", dtype="float32",
         fused=True, attn="manual", quant="int8a8", threads=16),
]


def make_prompt_ids(tok, text: str, length: int) -> torch.Tensor:
    """构造长度恰为 length 的 prompt（不足则重复文本，过长则截断）。"""
    ids = tok(text, return_tensors="pt").input_ids[0]
    while ids.numel() < length:
        ids = torch.cat([ids, ids])
    return ids[:length].unsqueeze(0)


def bench_engine(engine, ids, steps, repeats, warmup) -> list[dict]:
    rows = []
    device = torch.device(engine.device)
    batch = ids.shape[0]
    graph = engine.graph_decoder
    for r in range(warmup + repeats):
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        if graph is not None:
            graph.used = 0
            cache = graph.cache
        else:
            cache = engine.new_cache(batch, ids.shape[1] + steps)
        with Stopwatch(device) as sw, torch.inference_mode():
            logits = engine.forward(ids, 0, cache)
        ttft = sw.elapsed_ms()
        step_times = []
        nxt = logits.argmax(-1, keepdim=True)
        with torch.inference_mode():
            if graph is not None:
                graph.used = ids.shape[1]
            for s in range(steps):
                with Stopwatch(device) as sw2:
                    if graph is not None:
                        logits = graph.step(int(nxt[0, 0]))
                    else:
                        logits = engine.forward(nxt, ids.shape[1] + s, cache)
                step_times.append(sw2.elapsed_ms())
                nxt = logits.argmax(-1, keepdim=True)
        if device.type == "cuda":
            peak = torch.cuda.max_memory_allocated(device) / 2**20
        else:
            peak = rss_mb()
        del cache
        if r < warmup:
            continue
        rows.append(
            dict(ttft_ms=ttft, step_ms=step_times, peak_mem_mb=peak,
                 decode_ms=sum(step_times))
        )
    return rows


def bench_naive(model, ids, steps, repeats, warmup) -> list[dict]:
    rows = []
    device = torch.device(model.device)
    for r in range(warmup + repeats):
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        with Stopwatch(device) as sw, torch.inference_mode():
            logits = model.forward(ids)
        ttft = sw.elapsed_ms()
        seq = ids
        step_times = []
        with torch.inference_mode():
            for _ in range(steps):
                seq = torch.cat([seq, logits.argmax(-1, keepdim=True)], dim=1)
                with Stopwatch(device) as sw2:
                    logits = model.forward(seq)
                step_times.append(sw2.elapsed_ms())
        peak = (
            torch.cuda.max_memory_allocated(device) / 2**20
            if device.type == "cuda"
            else rss_mb()
        )
        if r < warmup:
            continue
        rows.append(
            dict(ttft_ms=ttft, step_ms=step_times, peak_mem_mb=peak,
                 decode_ms=sum(step_times))
        )
    return rows


def summarize_cfg(cfg_row, raw, cfg: Qwen3Config, math_bytes: int, machine) -> dict:
    ttfts = [r["ttft_ms"] for r in raw]
    steps = [s for r in raw for s in r["step_ms"]]
    total_ms = [r["decode_ms"] for r in raw]
    step_stats = summarize(steps)
    batch = cfg_row["batch"]
    tok_s = batch * 1000.0 / step_stats["median"] if step_stats["median"] else 0.0
    weight_mb = cfg_row.get("weight_bytes", 0) / 2**20
    seq_len = cfg_row["prompt_len"] + cfg_row["decode_steps"] // 2
    flops = decode_flops(cfg, seq_len, batch)
    nbytes = decode_bytes(cfg, seq_len, cfg_row.get("weight_bytes", 0), math_bytes, batch)
    rl = roofline_point(flops, nbytes, machine)
    floor = rl["floor_ms"]
    return {
        **{k: cfg_row[k] for k in ("config", "device", "dtype", "quant", "fused", "attn",
                                   "threads", "prompt_len", "decode_steps", "batch")},
        "ttft_ms": summarize(ttfts)["median"],
        "ttft_cv_pct": summarize(ttfts)["cv_pct"],
        "step_ms_median": step_stats["median"],
        "step_ms_min": step_stats["min"],
        "step_ms_cv_pct": step_stats["cv_pct"],
        "decode_tok_s": tok_s,
        "decode_total_ms": summarize(total_ms)["median"],
        "peak_mem_mb": max(r["peak_mem_mb"] for r in raw),
        "weight_mb": weight_mb,
        "arithmetic_intensity": rl["arithmetic_intensity"],
        "roofline_floor_ms": floor,
        "roofline_bound": rl["bound"],
        "roofline_eff_pct": floor / step_stats["median"] * 100.0,
        "flops_per_step": flops,
        "gflops_achieved": flops / (step_stats["median"] / 1e3) / 1e9,
        "prefill_tflops": prefill_flops(cfg, cfg_row["prompt_len"]) / (summarize(ttfts)["median"] / 1e3) / 1e12,
        "repeats": len(raw),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt-len", type=int, default=128)
    ap.add_argument("--decode-steps", type=int, default=32)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--only", default="", help="只跑名字包含该子串的配置")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer(args.model)
    ids = make_prompt_ids(tok, BENCH_PROMPT, args.prompt_len)

    summary_rows, raw_rows = [], []
    weight_cache: dict[tuple, tuple] = {}

    for spec in CONFIGS:
        if args.only and args.only not in spec["name"]:
            continue
        device = spec["device"]
        dtype = DTYPES[spec["dtype"]]
        batch = spec.get("batch", 1)
        load_dtype = torch.float32 if device == "cpu" else dtype
        print(f"==> {spec['name']} ({device}, {spec['dtype']}, batch={batch})", flush=True)
        cfg, w = load_weights(args.model, load_dtype, device)
        try:
            if spec["kind"] == "naive":
                model = NaiveModel(cfg, w, device)
                raw = bench_naive(model, ids.to(device), args.decode_steps, args.repeats, args.warmup)
                weight_bytes = w.nbytes()
                del model
            else:
                engine = Qwen3Engine(
                    cfg, w, device, dtype,
                    fused=spec.get("fused", True),
                    attn=spec.get("attn", "sdpa"),
                    quant=spec.get("quant", "none"),
                    threads=spec.get("threads"),
                    max_len=args.prompt_len + args.decode_steps + 8,
                )
                if spec.get("graph"):
                    engine.enable_cuda_graph()
                # 引擎已持有自己的权重副本，及时释放加载器中的原始权重，
                # 否则峰值显存统计会把两份权重都算进去（对 fused 配置尤其明显）
                weight_bytes = engine.memory_footprint()["weight_bytes"]
                del w
                w = None
                gc.collect()
                torch.cuda.empty_cache()
                ids_b = ids.repeat(batch, 1).to(device)
                raw = bench_engine(engine, ids_b, args.decode_steps, args.repeats, args.warmup)
                del engine
            cfg_row = dict(
                config=spec["name"], device=device, dtype=spec["dtype"],
                quant=spec.get("quant", "none"), fused=spec.get("fused", True),
                attn=spec.get("attn", "sdpa"), threads=spec.get("threads", ""),
                prompt_len=args.prompt_len, decode_steps=args.decode_steps, batch=batch,
                weight_bytes=weight_bytes,
            )
            for i, r in enumerate(raw):
                raw_rows.append({**{k: cfg_row[k] for k in cfg_row if k != "weight_bytes"},
                                 "repeat": i, "ttft_ms": r["ttft_ms"],
                                 "decode_total_ms": r["decode_ms"],
                                 "step_ms_median": sorted(r["step_ms"])[len(r["step_ms"]) // 2],
                                 "peak_mem_mb": r["peak_mem_mb"]})
            math_bytes = 4 if dtype == torch.float32 or device == "cpu" else 2
            machine = RTX4060_LAPTOP if device == "cuda" else I7_14650HX
            machine_json = outdir / "machine.json"
            if machine_json.exists():
                gpu_profile, cpu_profile = profile_from_json(str(machine_json))
                machine = gpu_profile if device == "cuda" else cpu_profile
            summary_rows.append(summarize_cfg(cfg_row, raw, cfg, math_bytes, machine))
            print(f"    ttft={summary_rows[-1]['ttft_ms']:.1f} ms  "
                  f"decode={summary_rows[-1]['decode_tok_s']:.1f} tok/s  "
                  f"peak={summary_rows[-1]['peak_mem_mb']:.0f} MB", flush=True)
        finally:
            del w
            gc.collect()
            torch.cuda.empty_cache()

    if raw_rows:
        with open(outdir / "bench_raw.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
            writer.writeheader()
            writer.writerows(raw_rows)
    if summary_rows:
        with open(outdir / "bench_summary.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)

    meta = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cpu": platform.processor(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "prompt_len": args.prompt_len,
        "decode_steps": args.decode_steps,
        "repeats": args.repeats,
        "summary": summary_rows,
    }
    with open(outdir / "bench.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"已写入 {outdir}/bench_summary.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
