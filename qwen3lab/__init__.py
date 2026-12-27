"""qwen3-infer-lab：Qwen3-0.6B 单机推理优化实验内核。

模块划分：
- config / loader：模型结构与权重读取
- ops：RMSNorm、RoPE、注意力等基础算子
- reference：基线（无 KV-cache 的 fp32 教科书写法）
- engine：优化引擎（KV-cache / 融合 / SDPA / INT8）
- quant：INT8 量化与两条 GEMM 路径
- roofline / metrics：性能模型与测量工具
"""

__version__ = "0.3.0"
