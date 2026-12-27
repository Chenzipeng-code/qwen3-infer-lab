"""INT8 量化的数值正确性与误差界测试。"""

from __future__ import annotations

import unittest

import torch
import torch.nn.functional as F

from qwen3lab.quant import (
    Int8DynamicLinear,
    dequantize,
    linear_int8_weight,
    quant_stats,
    quantize_int8,
)


class TestQuant(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.w = torch.randn(64, 32) * 0.05
        self.x = torch.randn(4, 32)

    def test_quantization_error_bound(self):
        qw = quantize_int8(self.w)
        err = (dequantize(qw) - self.w).abs().max()
        # 对称量化每通道最大误差不超过 scale/2
        bound = (qw.scale / 2).max()
        self.assertLessEqual(float(err), float(bound) + 1e-6)

    def test_weight_bytes_shrinks(self):
        stats = quant_stats(self.w, quantize_int8(self.w))
        self.assertLess(stats["bytes_int8"], stats["bytes_fp16"] * 0.6)
        self.assertLess(stats["rel_l2_err"], 0.02)

    def test_w8a16_close_to_fp(self):
        qw = quantize_int8(self.w)
        got = linear_int8_weight(self.x, qw)
        want = F.linear(self.x, self.w)
        rel = (got - want).norm() / want.norm()
        self.assertLess(float(rel), 0.05)

    def test_w8a8_close_to_fp(self):
        layer = Int8DynamicLinear.from_weight(self.w)
        got = layer(self.x)
        want = F.linear(self.x, self.w)
        rel = (got - want).norm() / want.norm()
        self.assertLess(float(rel), 0.08)

    def test_int8_dynamic_keeps_shape(self):
        layer = Int8DynamicLinear.from_weight(self.w)
        out = layer(torch.randn(2, 3, 32))
        self.assertEqual(out.shape, (2, 3, 64))


if __name__ == "__main__":
    unittest.main()
