"""自研引擎的正确性校验：与 HuggingFace 官方实现逐 logits 对拍，并检查量化和 KV-cache 的等价性。

结果写入 results/correctness.json。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qwen3lab.config import Qwen3Config
from qwen3lab.engine import Qwen3Engine
from qwen3lab.loader import load_tokenizer, load_weights
from qwen3lab.prompts import EVAL_PROMPTS
from qwen3lab.quant import dequantize, quantize_int8


PROMPTS = EVAL_PROMPTS


def compare(a: torch.Tensor, b: torch.Tensor) -> dict:
    a = a.float().flatten()
    b = b.float().flatten()
    diff = (a - b).abs()
    top1 = int(a.argmax()) == int(b.argmax())
    top5_a = set(torch.topk(a, 5).indices.tolist())
    top5_b = set(torch.topk(b, 5).indices.tolist())
    return {
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "top1_match": top1,
        "top5_overlap": len(top5_a & top5_b) / 5.0,
    }


def hf_logits(model_dir: str, ids: torch.Tensor) -> torch.Tensor:
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        model_dir, torch_dtype=torch.bfloat16, device_map="cuda"
    ).eval()
    with torch.inference_mode():
        out = model(input_ids=ids.to("cuda")).logits[:, -1]
    del model
    torch.cuda.empty_cache()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="本地模型目录")
    ap.add_argument("--out", default="results/correctness.json")
    ap.add_argument("--steps", type=int, default=12, help="量化一致性检查的生成步数")
    args = ap.parse_args()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer(args.model)
    cfg, w_bf16 = load_weights(args.model, torch.bfloat16, "cuda")
    report: dict = {"model": os.path.abspath(args.model), "torch": torch.__version__}

    # ---- 1. 与 HuggingFace 官方实现对比（bf16，同一权重）----
    engine = Qwen3Engine(cfg, w_bf16, "cuda", torch.bfloat16, fused=True, attn="sdpa")
    hf_cmp = []
    for text in PROMPTS:
        ids = tok(text, return_tensors="pt").input_ids
        with torch.inference_mode():
            mine = engine.forward(ids, 0, engine.new_cache(1, ids.shape[1]))
        ref = hf_logits(args.model, ids)
        row = {"prompt": text[:24], "tokens": int(ids.shape[1])}
        row.update(compare(ref, mine))
        hf_cmp.append(row)
        print(f"[hf] {row}")
    report["vs_huggingface"] = hf_cmp

    # ---- 2. KV-cache 等价性：带 cache 单步解码 vs 每步全量前向 ----
    # 用 fp32 CPU 引擎做严格对拍，排除 bf16 累加顺序带来的噪声
    cfg32, w32 = load_weights(args.model, torch.float32, "cpu")
    eng32 = Qwen3Engine(cfg32, w32, "cpu", torch.float32, fused=True, attn="manual")
    ids_cpu = tok(PROMPTS[0], return_tensors="pt").input_ids
    x = ids_cpu
    with torch.inference_mode():
        cache = eng32.new_cache(1, ids_cpu.shape[1] + 8)
        cached = [eng32.forward(ids_cpu, 0, cache)]
        for step in range(1, 8):
            nxt = cached[-1].argmax(-1, keepdim=True)
            cached.append(eng32.forward(nxt, ids_cpu.shape[1] + step - 1, cache))
        full = []
        for _ in range(8):
            full.append(eng32.forward(x, 0, None))
            x = torch.cat([x, full[-1].argmax(-1, keepdim=True)], dim=1)
    diffs = [float((c - f).abs().max()) for c, f in zip(cached, full)]
    report["kv_cache_equivalence"] = {
        "dtype": "float32/cpu",
        "max_abs_diff_per_step": diffs,
        "max_abs_diff": max(diffs),
    }
    print(f"[kvcache] max diff = {max(diffs):.3e}")
    del w32, eng32

    # ---- 3. INT8 权重量化误差与端到端一致性 ----
    errs = []
    for _, name, w in w_bf16.linear_items():
        qw = quantize_int8(w)
        ref = w.float()
        dq = dequantize(qw)
        errs.append(float((dq - ref).norm() / ref.norm()))
    engine_q = Qwen3Engine(cfg, w_bf16, "cuda", torch.bfloat16, fused=True, attn="sdpa", quant="int8w")
    ids = tok(PROMPTS[1], return_tensors="pt").input_ids.to("cuda")
    with torch.inference_mode():
        # (a) 自由生成：量化会放大误差，序列一旦分叉后续必然不同，仅作端到端参考
        free_ref = engine.generate(ids, args.steps)[0]
        free_q = engine_q.generate(ids, args.steps)[0]
        free_agree = sum(a == b for a, b in zip(free_ref, free_q)) / len(free_ref)
        # (b) 教师强制：固定同一条参考序列，逐位置比较 logits 的 top-1 是否一致
        seq = torch.cat([ids, torch.tensor([free_ref], device="cuda", dtype=ids.dtype)], dim=1)
        agree, diffs = [], []
        c1 = engine.new_cache(1, seq.shape[1])
        c2 = engine_q.new_cache(1, seq.shape[1])
        l_ref = engine.forward(ids, 0, c1)
        l_q = engine_q.forward(ids, 0, c2)
        for pos in range(ids.shape[1] - 1, seq.shape[1] - 1):
            agree.append(int(l_ref.argmax(-1)) == int(l_q.argmax(-1)))
            diffs.append(float((l_ref - l_q).abs().max()))
            nxt = seq[:, pos + 1 : pos + 2]
            l_ref = engine.forward(nxt, pos + 1, c1)
            l_q = engine_q.forward(nxt, pos + 1, c2)
    report["int8_weight_only"] = {
        "layers_checked": len(errs),
        "mean_rel_l2_err": sum(errs) / len(errs),
        "max_rel_l2_err": max(errs),
        "teacher_forced_top1_agreement": sum(agree) / len(agree),
        "teacher_forced_positions": len(agree),
        "teacher_forced_mean_max_abs_diff": sum(diffs) / len(diffs),
        "free_running_top1_agreement": free_agree,
        "free_running_steps": len(free_ref),
    }
    print(
        f"[int8w] rel_l2={sum(errs)/len(errs):.4f} "
        f"teacher_top1={sum(agree)/len(agree):.2%} free_top1={free_agree:.2%}"
    )

    # ---- 4. CUDA Graph 解码路径与常规解码路径的一致性 ----
    if torch.cuda.is_available():
        cfg32g, w32g = load_weights(args.model, torch.float32, "cuda")
        eng = Qwen3Engine(cfg32g, w32g, "cuda", torch.float32, fused=True, attn="auto", max_len=96)
        ids_g = tok(PROMPTS[2], return_tensors="pt").input_ids.to("cuda")
        with torch.inference_mode():
            cache = eng.new_cache(1, 96)
            l_ref = eng.forward(ids_g, 0, cache)
            graph = eng.enable_cuda_graph(96)
            graph.used = 0
            l_g = eng.forward(ids_g, 0, graph.cache)
            graph.used = ids_g.shape[1]
            diffs, agree = [float((l_ref - l_g).abs().max())], []
            for step in range(10):
                tok_id = int(l_ref.argmax(-1))
                l_ref = eng.forward(
                    torch.tensor([[tok_id]], device="cuda"), ids_g.shape[1] + step, cache
                )
                l_g = graph.step(tok_id)
                diffs.append(float((l_ref - l_g).abs().max()))
                agree.append(int(l_ref.argmax(-1)) == int(l_g.argmax(-1)))
        report["cuda_graph_equivalence"] = {
            "dtype": "float32/cuda",
            "max_abs_diff_per_step": diffs,
            "max_abs_diff": max(diffs),
            "greedy_top1_agreement": sum(agree) / len(agree),
        }
        print(f"[cudagraph] max diff = {max(diffs):.3e}, top1 agree = {sum(agree)/len(agree):.0%}")
        del w32g, eng
        torch.cuda.empty_cache()

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"已写入 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
