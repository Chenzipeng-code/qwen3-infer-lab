# qwen3-infer-lab

> 《计算机组成与体系结构》课程项目 —— 题目（四）Qwen / Gemma 开源小模型推理优化
> 目标：在**单机**（RTX 4060 Laptop + i7-14650HX）上把 Qwen3-0.6B 的解码吞吐、首 token 延迟和内存占用压到硬件上限附近，并用 Roofline 模型解释每一项优化的收益来自哪里。

本项目不依赖 transformers 的 `generate`/模型前向：核心前向、KV-cache、注意力、量化 GEMM 全部自研，transformers 只用于**分词**和**正确性对拍**（`scripts/run_correctness.py`）。

## 1. 环境

| 项 | 值 |
| --- | --- |
| CPU | Intel Core i7-14650HX（8P+8E / 24 线程） |
| 内存 | 15.7 GB DDR5 |
| GPU | NVIDIA RTX 4060 Laptop 8 GB（AD107，sm_89，128-bit GDDR6） |
| OS | Windows 11 |
| Python | 3.12 |
| PyTorch | 2.9.0+cu126 |
| 编译器 / flags | PyTorch 预编译 wheel（MSVC 19.x 构建）；CUDA 12.6；CPU 侧由 oneDNN/MKL 自动分派 AVX2 + VNNI |

```powershell
py -3.12 -m pip install -r requirements.txt
$env:HF_ENDPOINT = "https://hf-mirror.com"     # 国内镜像（可选）
python scripts/fetch_model.py                   # 下载 Qwen/Qwen3-0.6B（Apache-2.0）
```

## 2. 快速开始

```powershell
# 1) 单元测试：算子 / 量化 / 结构等价性（CPU，秒级，不需下载权重）
python -m unittest discover -s tests -t .

# 2) 正确性对拍：与 HuggingFace 官方实现对比 logits，并检查 KV-cache 与量化的一致性
python scripts/run_correctness.py --model <模型目录>

# 3) 机器实测算力/带宽（Roofline 的天花板）
python scripts/measure_machine.py

# 4) 主实验：8 个配置 × 预热 1 次 + 重复 3 次
python scripts/run_bench.py --model <模型目录> --prompt-len 128 --decode-steps 32 --repeats 3

# 5) 出图
python scripts/make_figures.py
```

结果落在 `results/`：`bench_raw.csv`（每次重复的原始测量）、`bench_summary.csv`（中位数汇总）、`bench.json`、`machine.json`、`correctness.json`、`fig_*.png`。

## 3. 目录结构

```
qwen3lab/
├── config.py      Qwen3 结构参数（来自官方 config.json）
├── loader.py      safetensors → 紧凑权重结构（QKV / gate-up 可在加载期融合）
├── ops.py         RMSNorm、RoPE 查表、分块线性层、手写注意力 / SDPA
├── reference.py   基线 B0：无 KV-cache、fp32、逐步全量重算
├── engine.py      优化引擎：KV-cache、算子融合、SDPA、INT8（可逐项开关）
├── quant.py       per-channel INT8 权重量化 + W8A16 / W8A8 两条 GEMM 路径
├── roofline.py    FLOPs / 字节数解析模型与 Roofline 折算
└── metrics.py     统一计时口径（cudaEvent / perf_counter）、峰值内存
scripts/           fetch_model / run_correctness / measure_machine / run_bench / make_figures
tests/             18 个单元测试（算子、量化误差界、四条前向路径等价性）
results/           原始测量与图表（由脚本生成，参与评分的数据来源见 docs）
```

## 4. 优化阶梯（每级只加一项）

| 代号 | 改动 | 预期收益来源 |
| --- | --- | --- |
| B0 | 无 KV-cache，每步重算整段前缀，fp32，Q/K/V 与 Gate/Up 独立 GEMM，每步重算 RoPE，手写注意力 | 基线 |
| B1 | + KV-cache（预填充/解码分离，prefill 批量、decode 单步）+ 半精度权重 | 消除 O(T²) 重复计算，权重流量减半 |
| O1 | + QKV / Gate-Up 融合 GEMM、RoPE 预计算查表、SDPA（FlashAttention 内核，免 materialize `[T,S]`） | 减少 kernel 启动与中间张量访存 |
| O2 | + INT8 权重量化（per-channel 对称，W8A16 动态反量化） | 权重字节再减半，解码受带宽限制时直接换吞吐；显存占用下降 |
| O3 | + 批量解码（batch=4/8） | 权重读一次服务多个请求，摊薄访存 |
| O4 | + CUDA Graph 固化解码步（动态 pos 用设备侧标量 + scatter 写入） | 把每步约 2000 次 kernel 启动压成一次提交，消除调度开销 |
| O5 | O4 + INT8 权重 | 观察“调度问题解决后”量化还剩多少收益 |
| C1/C2 | CPU 侧对照：fp32 引擎 vs W8A8 动态量化（`torch._int_mm`，VNNI） | 整数点积算力是 fp32 的数倍 |

## 5. 统一测法（口径）

- **TTFT**：prefill 一次前向的墙钟时间（含 KV 写入），GPU 用 `cudaEvent` 计时。
- **解码吞吐**：固定生成 32 步（贪婪解码），`batch × 1000 / 每步耗时中位数`。
- **每步耗时**：逐步计时后取全部重复步的中位数，报告离散系数（CV）。
- **峰值内存**：GPU 用 `torch.cuda.max_memory_allocated`（权重 + KV cache + 激活），CPU 用进程 RSS。
- 每个配置先预热 1 次再测 3 次；每个配置独占进程内的权重加载，测完即释放。
- 所有配置使用**同一段 prompt、同一份权重、同一解码步数**，只改被测优化项。

## 6. 结果

prompt 128 token、生成 32 步、预热 1 + 重复 3、取中位数（完整数据见 `results/bench_summary.csv`）：

| 配置 | 说明 | TTFT (ms) | 解码 (tok/s) | 相对基线 | 峰值内存 (MB) | Roofline 达成率 |
| --- | --- | --- | --- | --- | --- | --- |
| B0 | 教科书基线：fp32 / 无 KV-cache | 40.5 | 23.3 | 1.00× | 2302 | 29.1% |
| B1 | + KV-cache + bf16 | 38.5 | 32.0 | 1.37× | 1169 | 19.9% |
| O1 | + QKV/MLP 融合 + RoPE 查表 + 自适应注意力 | 41.6 | 35.2 | 1.51× | 1176 | 22.0% |
| O2 | + INT8 权重量化（W8A16） | 50.7 | 29.6 | 1.27× | 777 | 11.8% |
| O3 | 批处理 batch=8 | 78.1 | 263.0 | 11.3×（聚合） | 1405 | 22.5% |
| O4 | + CUDA Graph 固化解码步 | 39.4 | **121.9** | **5.23×** | 1193 | **76.0%** |
| O5 | Graph + INT8 | 50.8 | 76.9 | 3.30× | 811 | 30.5% |
| C1 | CPU fp32 引擎（16 线程） | 708.9 | 6.3 | — | 4575 | 50.8% |
| C2 | CPU W8A8 动态量化 | 22182 | 2.4 | — | 4901 | 8.9% |

结论要点：

- 解码每步要读 1.14 GB 权重，实测显存带宽 194 GB/s → 理论上界 6.2 ms/步；O4 实测 8.2 ms/步（76% 达成率），已接近硬件上限。
- 单看算法（KV-cache）只拿到 1.37×；真正的瓶颈是**每步约 2000 次小 kernel 启动**（Windows/WDDM 下约 20 µs/次）。CUDA Graph 把解码步压成一次提交，把 32 ms/步降到 8.2 ms/步。
- INT8 权重量化把权重从 1137 MB 降到 718 MB，但通用库没有“反量化 + GEMV”融合内核，额外读写让吞吐下降 16%；在 CPU 上 `torch._int_mm` 甚至只有 5.3 GOPS（未走 VNNI）。**字节数减少只有在 kernel 支持时才转化为速度**。
- 正确性：与 HuggingFace bf16 实现 top-1 全部一致（`max|Δlogit| ≤ 0.24`）；fp32 下 KV-cache 与全量前向差 1.9e-5、CUDA Graph 与常规路径差 1.6e-5；INT8 权重相对误差 0.92%，教师强制/自由生成 top-1 一致率均 100%。

## 7. 数据来源与许可

| 资产 | 出处 | 版本 / 校验 | 许可 |
| --- | --- | --- | --- |
| 模型权重 Qwen3-0.6B | HuggingFace `Qwen/Qwen3-0.6B`（镜像 hf-mirror.com） | `model.safetensors` 1433.7 MB，仓库 revision 见 `results/` 中 `bench.json` 的加载路径 | Apache-2.0 |
| 分词器 | 同上 | `tokenizer.json` | Apache-2.0 |
| 评测文本 | 本项目自写 | 见 `data/prompts.jsonl` | 随本仓库 |

代码许可见 `LICENSE`（MIT）。

## 8. AI 使用说明

项目报告第六节给出了逐项说明；核心原则：**AI 生成的代码必须能被单元测试与对拍脚本验证**。所有实验数据均由 `scripts/` 下的脚本在本机实际运行得到，未手工编辑。
