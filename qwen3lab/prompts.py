"""评测用输入文本（本项目自写，无版权问题；对应资料仓库 data/prompts.jsonl）。"""

from __future__ import annotations

# 基准测试统一使用的 prompt：约 120 个 token 的中文技术说明，长度稳定、语义连贯
BENCH_PROMPT = (
    "Roofline 模型把程序性能表示为算力上限与带宽上限的折中。"
    "在解码阶段，每生成一个 token 都要把全部权重读一遍，因此算术强度很低，"
    "性能由内存带宽决定。要提升吞吐，要么减少每个字节承载的计算量，"
    "要么让同一批权重服务更多请求。"
)

# 正确性对拍使用的中英混合输入
EVAL_PROMPTS = [
    "计算机体系结构课程项目：把一个真实负载转化为架构方案并做定量分析。",
    "Qwen3 是阿里通义千问开源的小规模语言模型系列。",
    "def fib(n):\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n",
    "The key idea of roofline analysis is",
]
