"""基础算子的数值正确性测试。"""

from __future__ import annotations

import math
import unittest

import torch

from qwen3lab.config import Qwen3Config
from qwen3lab.ops import (
    apply_rope,
    attention_manual,
    attention_sdpa,
    linear,
    linear_chunked,
    repeat_kv,
    rms_norm,
    rope_tables,
    silu_mul,
)


class TestOps(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_rms_norm(self):
        x = torch.randn(2, 5, 32)
        w = torch.randn(32)
        got = rms_norm(x, w, 1e-6)
        var = x.pow(2).mean(-1, keepdim=True)
        want = x / torch.sqrt(var + 1e-6) * w
        self.assertTrue(torch.allclose(got, want, atol=1e-6))

    def test_rope_matches_formula(self):
        cfg = Qwen3Config(head_dim=8, rope_theta=10000.0)
        cos, sin = rope_tables(cfg.head_dim, 16, cfg.rope_theta, torch.device("cpu"), torch.float32)
        # 位置 0 的 cos=1, sin=0
        self.assertTrue(torch.allclose(cos[0], torch.ones(cfg.head_dim)))
        self.assertTrue(torch.allclose(sin[0], torch.zeros(cfg.head_dim)))
        x = torch.randn(1, 2, 16, cfg.head_dim)
        y = apply_rope(x, cos, sin)
        # RoPE 保范数：每个偶数/奇数维配对旋转后模长不变
        self.assertAlmostEqual(
            float(y.norm()), float(x.norm()), places=4
        )

    def test_attention_decode_matches_manual(self):
        # 解码形状：q_len=1, kv_len=s（无因果掩码，可见全部历史）
        b, h, s, d = 2, 4, 7, 16
        q = torch.randn(b, h, 1, d)
        k = torch.randn(b, h, s, d)
        v = torch.randn(b, h, s, d)
        scale = 1 / math.sqrt(d)
        manual = attention_manual(q, k, v, 1, scale)
        sdpa = attention_sdpa(q, k, v, 1, scale)
        self.assertTrue(torch.allclose(manual, sdpa, atol=1e-5))

    def test_attention_prefill_matches_manual(self):
        # prefill 形状：q_len == kv_len，因果掩码
        b, h, t, d = 2, 4, 6, 16
        q, k, v = (torch.randn(b, h, t, d) for _ in range(3))
        scale = 1 / math.sqrt(d)
        manual = attention_manual(q, k, v, 1, scale)
        sdpa = attention_sdpa(q, k, v, 1, scale)
        self.assertTrue(torch.allclose(manual, sdpa, atol=1e-5))

    def test_attention_causal_mask(self):
        b, h, t, d = 1, 2, 4, 8
        q, k, v = (torch.randn(b, h, t, d) for _ in range(3))
        out = attention_sdpa(q, k, v, 1, 1 / math.sqrt(d))
        # 第一个位置只能看到自己
        manual = attention_manual(q, k, v, 1, 1 / math.sqrt(d))
        self.assertTrue(torch.allclose(out[:, :, 0], manual[:, :, 0], atol=1e-5))

    def test_gqa_repeat(self):
        x = torch.randn(1, 2, 3, 4)
        y = repeat_kv(x, 3)
        self.assertEqual(y.shape, (1, 6, 3, 4))
        self.assertTrue(torch.allclose(y[:, 0], y[:, 1]))
        self.assertTrue(torch.allclose(y[:, 0], x[:, 0]))

    def test_linear_chunked_matches_linear(self):
        x = torch.randn(300, 64)
        w = torch.randn(128, 64)
        self.assertTrue(
            torch.allclose(linear_chunked(x, w, chunk=64), linear(x, w), atol=1e-5)
        )

    def test_silu_mul(self):
        g, u = torch.randn(3, 4), torch.randn(3, 4)
        self.assertTrue(
            torch.allclose(silu_mul(g, u), torch.nn.functional.silu(g) * u)
        )


if __name__ == "__main__":
    unittest.main()
