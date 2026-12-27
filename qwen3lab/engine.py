"""优化引擎：KV-cache + 算子融合 + SDPA + INT8 量化，可逐项开关。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List

import torch
import torch.nn.functional as F

from .config import Qwen3Config
from .loader import Weights
from .ops import (
    apply_rope,
    attention_manual,
    attention_sdpa,
    linear,
    linear_chunked,
    rms_norm,
    rope_tables,
    silu_mul,
)
from .quant import Int8DynamicLinear, Int8Weight, linear_int8_weight, quantize_int8


class Projection:
    """线性层抽象：同一前向逻辑下切换 fp16 / W8A16 / W8A8 三种实现。"""

    def __init__(self, weight: torch.Tensor, quant: str = "none"):
        self.quant = quant
        self.w = None
        self.qw = None
        self.int8 = None
        if quant == "int8w":
            self.qw = quantize_int8(weight)
        elif quant == "int8a8":
            self.int8 = Int8DynamicLinear.from_weight(weight)
        elif quant == "none":
            self.w = weight
        else:
            raise ValueError(f"未知量化模式: {quant}")

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.quant == "int8w":
            return linear_int8_weight(x, self.qw)
        if self.quant == "int8a8":
            return self.int8(x)
        if x.dim() == 3 and x.shape[1] > 256:
            return linear_chunked(x.reshape(-1, x.shape[-1]), self.w).view(
                *x.shape[:-1], self.w.shape[0]
            )
        return linear(x, self.w)

    def nbytes(self) -> int:
        if self.quant == "int8w":
            return self.qw.nbytes
        if self.quant == "int8a8":
            return self.int8.q.numel() + self.int8.scale.numel() * 4
        if self.w is not None:
            return self.w.numel() * self.w.element_size()
        return 0


@dataclass
class _Layer:
    input_norm: torch.Tensor
    post_norm: torch.Tensor
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    q: Projection
    k: Projection
    v: Projection
    wo: Projection
    gate: Projection
    up: Projection
    wdown: Projection
    qkv: Projection | None = None      # fused 时启用
    gate_up: Projection | None = None  # fused 时启用


class KVCache:
    """按层预分配的 KV cache：[B, kv_heads, max_len, head_dim]。"""

    def __init__(
        self,
        cfg: Qwen3Config,
        batch: int,
        max_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ):
        shape = (batch, cfg.num_key_value_heads, max_len, cfg.head_dim)
        self.k = [
            torch.zeros(shape, device=device, dtype=dtype)
            for _ in range(cfg.num_hidden_layers)
        ]
        self.v = [
            torch.zeros(shape, device=device, dtype=dtype)
            for _ in range(cfg.num_hidden_layers)
        ]
        self.max_len = max_len

    def write(self, i: int, pos: int, k: torch.Tensor, v: torch.Tensor) -> None:
        t = k.shape[2]
        self.k[i][:, :, pos : pos + t] = k
        self.v[i][:, :, pos : pos + t] = v

    def read(self, i: int, end: int):
        return self.k[i][:, :, :end], self.v[i][:, :, :end]

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.k + self.v)


class GraphDecoder:
    """把单个解码步固化为一张 CUDA Graph。

    动机：解码是带宽受限的（每步读 1.4 GB 权重），但实现上每步要发起约 2000 次
    小 kernel 启动（28 层 × 约 60 个算子）。在 Windows/WDDM 上单次启动约 20 µs，
    调度开销可达 40 ms，远大于 GPU 真正计算的 11 ms。CUDA Graph 把整个解码步
    打包成一次提交，把这段时间压到微秒级。

    为了保持形状静态、同时支持逐 token 递增的位置，位置用**设备侧标量张量**表达：
    - KV cache 用 ``scatter_`` 以动态下标写入（对应位置取 pos）；
    - 注意力在固定的 ``max_len`` 视窗上计算，用 ``arange(max_len) <= pos`` 生成掩码。
    """

    def __init__(self, engine: "Qwen3Engine", max_len: int):
        if engine.device.type != "cuda":
            raise RuntimeError("CUDA Graph 仅在 CUDA 设备上可用")
        self.engine = engine
        self.max_len = max_len
        self.pos = torch.zeros((), dtype=torch.long, device=engine.device)
        self.token = torch.zeros((1, 1), dtype=torch.long, device=engine.device)
        self.cache = engine.new_cache(1, max_len)
        self.used = 0
        self._arange = torch.arange(max_len, device=engine.device)

        # 预热（在旁路 stream 上跑稳态 kernel），再捕获
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.inference_mode(), torch.cuda.stream(stream):
            for _ in range(3):
                self._forward_static()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(self.graph):
            self.logits = self._forward_static()

    def _forward_static(self) -> torch.Tensor:
        cfg = self.engine.cfg
        nh, kvh, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        n_rep = nh // kvh
        x = self.engine.embed[self.token]                      # [1, 1, H]
        cos = self.engine.rope_cos.index_select(0, self.pos.view(1))  # [1, D]
        sin = self.engine.rope_sin.index_select(0, self.pos.view(1))
        qmask = (self._arange <= self.pos).view(1, 1, 1, self.max_len)
        idx = self.pos.view(1, 1, 1, 1).expand(1, kvh, 1, hd)

        for i, layer in enumerate(self.engine.layers):
            h = rms_norm(x, layer.input_norm, cfg.rms_norm_eps)
            if self.engine.fused:
                qkv = layer.qkv(h)
                q = qkv[..., : cfg.q_dim]
                k = qkv[..., cfg.q_dim : cfg.q_dim + cfg.kv_dim]
                v = qkv[..., cfg.q_dim + cfg.kv_dim :]
            else:
                q, k, v = layer.q(h), layer.k(h), layer.v(h)
            q = q.view(1, 1, nh, hd).transpose(1, 2)
            k = k.view(1, 1, kvh, hd).transpose(1, 2)
            v = v.view(1, 1, kvh, hd).transpose(1, 2)
            q = apply_rope(rms_norm(q, layer.q_norm, cfg.rms_norm_eps), cos, sin)
            k = apply_rope(rms_norm(k, layer.k_norm, cfg.rms_norm_eps), cos, sin)

            self.cache.k[i].scatter_(2, idx, k)
            self.cache.v[i].scatter_(2, idx, v)
            o = F.scaled_dot_product_attention(
                q, self.cache.k[i], self.cache.v[i],
                attn_mask=qmask, scale=self.engine.scale, enable_gqa=n_rep > 1,
            )
            o = o.transpose(1, 2).reshape(1, 1, cfg.q_dim)
            x = x + layer.wo(o)

            h = rms_norm(x, layer.post_norm, cfg.rms_norm_eps)
            if self.engine.fused:
                gu = layer.gate_up(h)
                gate = gu[..., : cfg.intermediate_size]
                up = gu[..., cfg.intermediate_size :]
            else:
                gate, up = layer.gate(h), layer.up(h)
            x = x + layer.wdown(silu_mul(gate, up))

        x = rms_norm(x, self.engine.final_norm, cfg.rms_norm_eps)
        return x[:, -1] @ self.engine.head.t()

    def step(self, token: int) -> torch.Tensor:
        if self.used >= self.max_len:
            raise RuntimeError("CUDA Graph 解码器超出捕获时预留的最大长度")
        self.token.fill_(token)
        self.pos.fill_(self.used)
        self.graph.replay()
        self.used += 1
        return self.logits


class Qwen3Engine:
    """可配置的推理引擎。

    参数
    ----
    fused : 是否把 QKV、Gate/Up 融合成单次 GEMM（减少权重读取次数与 kernel 启动开销）
    attn  : "manual"（显式 [T,S] 分数矩阵）或 "sdpa"（FlashAttention / mem-efficient 内核）
    quant : "none" | "int8w"（权重量化）| "int8a8"（权重+激活动态量化，CPU）
    """

    def __init__(
        self,
        cfg: Qwen3Config,
        weights: Weights,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        *,
        fused: bool = True,
        attn: str = "sdpa",
        quant: str = "none",
        max_len: int = 2048,
        threads: int | None = None,
    ):
        self.cfg = cfg
        self.device = torch.device(device)
        self.dtype = dtype
        self.fused = fused
        self.attn_impl = attn
        self.quant = quant
        if threads:
            torch.set_num_threads(threads)

        self.embed = weights.embed.to(self.device)
        self.final_norm = weights.final_norm.to(self.device)
        self.head = (weights.lm_head or weights.embed).to(self.device)

        def proj(w: torch.Tensor) -> Projection:
            return Projection(w.to(self.device), quant)

        self.layers: List[_Layer] = []
        for lw in weights.layers:
            layer = _Layer(
                input_norm=lw.input_norm.to(self.device),
                post_norm=lw.post_norm.to(self.device),
                q_norm=lw.q_norm.to(self.device),
                k_norm=lw.k_norm.to(self.device),
                q=proj(lw.wq),
                k=proj(lw.wk),
                v=proj(lw.wv),
                wo=proj(lw.wo),
                gate=proj(lw.wgate),
                up=proj(lw.wup),
                wdown=proj(lw.wdown),
            )
            if fused:
                layer.qkv = Projection(
                    torch.cat([lw.wq, lw.wk, lw.wv], dim=0).to(self.device), quant
                )
                layer.gate_up = Projection(
                    torch.cat([lw.wgate, lw.wup], dim=0).to(self.device), quant
                )
                # 融合后不再需要单独的三份权重，释放内存以便公平对比峰值占用
                layer.q = layer.k = layer.v = layer.gate = layer.up = None
            self.layers.append(layer)

        self.rope_cos, self.rope_sin = rope_tables(
            cfg.head_dim, max_len, cfg.rope_theta, self.device, self.dtype
        )
        self.scale = 1.0 / math.sqrt(cfg.head_dim)
        self.max_len = max_len
        self.graph_decoder: GraphDecoder | None = None

    def enable_cuda_graph(self, max_len: int | None = None) -> "GraphDecoder":
        """开启 CUDA Graph 解码路径（仅 CUDA），长度上限默认沿用 max_len。"""
        self.graph_decoder = GraphDecoder(self, max_len or self.max_len)
        return self.graph_decoder

    # ------------------------------------------------------------------ 前向
    def forward(
        self, ids: torch.Tensor, pos: int, cache: KVCache | None
    ) -> torch.Tensor:
        """对 ids[B, T]（起始位置 pos）做前向，返回最后位置的 logits [B, V]。"""
        cfg = self.cfg
        ids = ids.to(self.device)
        b, t = ids.shape
        x = self.embed[ids]
        cos = self.rope_cos[pos : pos + t]
        sin = self.rope_sin[pos : pos + t]
        nh, kvh, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        n_rep = nh // kvh

        for i, layer in enumerate(self.layers):
            h = rms_norm(x, layer.input_norm, cfg.rms_norm_eps)
            if self.fused:
                qkv = layer.qkv(h)
                q = qkv[..., : cfg.q_dim]
                k = qkv[..., cfg.q_dim : cfg.q_dim + cfg.kv_dim]
                v = qkv[..., cfg.q_dim + cfg.kv_dim :]
            else:
                q, k, v = layer.q(h), layer.k(h), layer.v(h)
            q = q.view(b, t, nh, hd).transpose(1, 2)
            k = k.view(b, t, kvh, hd).transpose(1, 2)
            v = v.view(b, t, kvh, hd).transpose(1, 2)
            # Qwen3 的 QK-Norm：对每个头在 head_dim 上做 RMSNorm，再做 RoPE
            q = rms_norm(q, layer.q_norm, cfg.rms_norm_eps)
            k = rms_norm(k, layer.k_norm, cfg.rms_norm_eps)
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)

            if cache is not None:
                cache.write(i, pos, k, v)
                k_all, v_all = cache.read(i, pos + t)
            else:
                k_all, v_all = k, v

            if self.attn_impl == "auto":
                impl = "sdpa" if t > 1 else "manual"
            else:
                impl = self.attn_impl
            if impl == "sdpa":
                o = attention_sdpa(q, k_all, v_all, n_rep, self.scale)
            else:
                o = attention_manual(q, k_all, v_all, n_rep, self.scale)
            o = o.transpose(1, 2).reshape(b, t, cfg.q_dim)
            x = x + layer.wo(o)

            h = rms_norm(x, layer.post_norm, cfg.rms_norm_eps)
            if self.fused:
                gu = layer.gate_up(h)
                gate = gu[..., : cfg.intermediate_size]
                up = gu[..., cfg.intermediate_size :]
            else:
                gate, up = layer.gate(h), layer.up(h)
            x = x + layer.wdown(silu_mul(gate, up))

        x = rms_norm(x, self.final_norm, cfg.rms_norm_eps)
        return x[:, -1] @ self.head.t()

    # ------------------------------------------------------------------ 生成
    def new_cache(self, batch: int, max_len: int | None = None) -> KVCache:
        return KVCache(
            self.cfg,
            batch=batch,
            max_len=max_len or self.max_len,
            device=self.device,
            dtype=self.dtype,
        )

    @torch.inference_mode()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        eos_id: int | None = None,
        cache: KVCache | None = None,
    ) -> list[list[int]]:
        batch, t = prompt_ids.shape
        graph = self.graph_decoder if batch == 1 else None
        if graph is not None:
            graph.used = 0
            cache = graph.cache
        cache = cache or self.new_cache(batch, max_len=t + max_new_tokens)
        nxt = self.forward(prompt_ids, 0, cache).argmax(dim=-1, keepdim=True)
        if graph is not None:
            graph.used = t
        out = [nxt[:, 0].tolist()]
        for step in range(1, max_new_tokens):
            if graph is not None:
                nxt = graph.step(int(nxt[0, 0])).argmax(dim=-1, keepdim=True)
            else:
                nxt = self.forward(nxt, t + step - 1, cache).argmax(dim=-1, keepdim=True)
            out.append(nxt[:, 0].tolist())
        tokens = list(zip(*out))
        return [list(row[: max_new_tokens]) for row in tokens]

    def memory_footprint(self, batch: int = 1, seq_len: int = 512) -> dict:
        """核算权重与 KV cache 的静态字节数（理论值，用于 Roofline 分析）。"""
        wbytes = self.embed.numel() * self.embed.element_size()
        wbytes += self.final_norm.numel() * self.final_norm.element_size()
        if self.head is not self.embed:  # tied embedding 时 head 与 embed 是同一个张量
            wbytes += self.head.numel() * self.head.element_size()
        for layer in self.layers:
            items = [layer.qkv, layer.gate_up] if self.fused else [
                layer.q, layer.k, layer.v, layer.gate, layer.up
            ]
            for p in items + [layer.wo, layer.wdown]:
                if p is not None:
                    wbytes += p.nbytes()
        cfg = self.cfg
        kv = 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * cfg.head_dim
        kv *= seq_len * batch * (4 if self.dtype == torch.float32 else 2)
        return {"weight_bytes": wbytes, "kv_bytes": kv}
