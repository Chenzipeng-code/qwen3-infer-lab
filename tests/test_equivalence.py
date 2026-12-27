"""结构等价性测试：基线 / 引擎 / 融合 / KV-cache 四条路径必须数值一致。

在极小随机权重上运行，不依赖模型下载，可在 CI 中快速回归。
"""

from __future__ import annotations

import unittest

import torch

from qwen3lab.engine import Qwen3Engine
from qwen3lab.reference import NaiveModel
from tests.fixtures import TINY, make_weights


class TestEquivalence(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.cfg = TINY
        self.w = make_weights(TINY)
        self.ids = torch.randint(0, TINY.vocab_size, (1, 6))

    def _engine(self, **kw):
        return Qwen3Engine(self.cfg, self.w, device="cpu", dtype=torch.float32, **kw)

    def test_engine_matches_naive(self):
        naive = NaiveModel(self.cfg, self.w, "cpu")
        eng = self._engine(fused=True, attn="manual")
        with torch.inference_mode():
            a = naive.forward(self.ids)
            b = eng.forward(self.ids, 0, None)
        self.assertLess(float((a - b).abs().max()), 1e-4)

    def test_fused_matches_unfused(self):
        with torch.inference_mode():
            a = self._engine(fused=True, attn="manual").forward(self.ids, 0, None)
            b = self._engine(fused=False, attn="manual").forward(self.ids, 0, None)
        self.assertLess(float((a - b).abs().max()), 1e-4)

    def test_sdpa_matches_manual(self):
        with torch.inference_mode():
            a = self._engine(fused=True, attn="sdpa").forward(self.ids, 0, None)
            b = self._engine(fused=True, attn="manual").forward(self.ids, 0, None)
        self.assertLess(float((a - b).abs().max()), 1e-4)

    def test_kv_cache_matches_full_forward(self):
        eng = self._engine(fused=True, attn="sdpa")
        with torch.inference_mode():
            cache = eng.new_cache(1, 12)
            cached = eng.forward(self.ids, 0, cache)
            seq = self.ids
            for step in range(5):
                full = eng.forward(seq, 0, None)
                self.assertLess(float((cached - full).abs().max()), 1e-4)
                nxt = full.argmax(-1, keepdim=True)
                seq = torch.cat([seq, nxt], dim=1)
                cached = eng.forward(nxt, seq.shape[1] - 1, cache)

    def test_generate_matches_naive_greedy(self):
        naive = NaiveModel(self.cfg, self.w, "cpu")
        eng = self._engine(fused=True, attn="sdpa")
        ref = naive.generate(self.ids, 5)
        got = eng.generate(self.ids, 5)[0]
        self.assertEqual(ref, got)


if __name__ == "__main__":
    unittest.main()
