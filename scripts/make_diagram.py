"""生成报告用的系统结构与数据流图（纯 matplotlib 绘制，无外部依赖）。

产出 results/fig_architecture.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib import font_manager

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BOX_FC = "#eef3fa"
BOX_EC = "#2f6fb2"
OPT_FC = "#eaf5e1"
OPT_EC = "#5b9a3c"


def box(ax, x, y, w, h, text, fc=BOX_FC, ec=BOX_EC, fs=9):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
            fc=fc, ec=ec, lw=1.2,
        )
    )
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def arrow(ax, p1, p2, color="#555555"):
    ax.add_patch(
        FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=11,
                        lw=1.1, color=color, shrinkA=2, shrinkB=2)
    )


def main() -> None:
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # 第一列：输入与权重加载
    box(ax, 0.02, 0.74, 0.20, 0.10, "输入文本\n(prompt 128 token)")
    box(ax, 0.02, 0.50, 0.20, 0.10, "Qwen3-0.6B\nsafetensors 权重")
    box(ax, 0.02, 0.34, 0.20, 0.10, "加载期预处理\nQKV / Gate-Up 融合")
    box(ax, 0.02, 0.18, 0.20, 0.10, "INT8 per-channel\n量化 + 尺度表", fc=OPT_FC, ec=OPT_EC)

    # 第二列：prefill / decode
    box(ax, 0.30, 0.70, 0.24, 0.16,
        "Prefill（T=128）\n批量 GEMM → 写 KV cache\n输出首 token  (TTFT)")
    box(ax, 0.30, 0.40, 0.24, 0.16,
        "Decode（T=1 循环）\nGEMV + 读 KV cache\nSDPA / 手写注意力")

    # 第三列：逐层展开
    box(ax, 0.62, 0.66, 0.34, 0.10, "RMSNorm → QKV 投影 → RoPE(查表) → 注意力 → O 投影")
    box(ax, 0.62, 0.50, 0.34, 0.10, "RMSNorm → Gate/Up 融合投影 → SwiGLU → Down 投影")
    box(ax, 0.62, 0.34, 0.34, 0.10, "× 28 层，残差连接，推理全程 inference_mode")
    box(ax, 0.62, 0.16, 0.34, 0.11,
        "最终 RMSNorm → lm_head（与 embedding 共享）\n→ logits → argmax", fc=OPT_FC, ec=OPT_EC)

    # 第四列：测量与模型
    box(ax, 0.30, 0.06, 0.24, 0.12,
        "统一测量：cudaEvent 计时\nTTFT / 每步耗时 / 峰值显存")
    box(ax, 0.62, 0.02, 0.34, 0.10,
        "Roofline 解析模型：\nFLOPs / Bytes → 算术强度 → 理论上界")

    # 连线
    arrow(ax, (0.22, 0.79), (0.30, 0.79))
    arrow(ax, (0.22, 0.55), (0.30, 0.72))
    arrow(ax, (0.22, 0.39), (0.30, 0.46))
    arrow(ax, (0.22, 0.23), (0.30, 0.42))
    arrow(ax, (0.54, 0.78), (0.62, 0.72))
    arrow(ax, (0.54, 0.70), (0.62, 0.56))
    arrow(ax, (0.54, 0.48), (0.62, 0.40))
    arrow(ax, (0.42, 0.70), (0.42, 0.56))
    arrow(ax, (0.54, 0.44), (0.62, 0.23))
    arrow(ax, (0.42, 0.40), (0.42, 0.18))
    arrow(ax, (0.54, 0.14), (0.62, 0.10), color="#5b9a3c")

    ax.text(0.13, 0.955, "① 权重与输入", ha="center", fontsize=10, fontweight="bold")
    ax.text(0.42, 0.955, "② 两段式执行", ha="center", fontsize=10, fontweight="bold")
    ax.text(0.79, 0.955, "③ 单层数据流", ha="center", fontsize=10, fontweight="bold")
    ax.set_title("Qwen3-0.6B 自研推理引擎结构与数据流", fontsize=12)

    out = Path("results") / "fig_architecture.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("已生成", out)


if __name__ == "__main__":
    main()
