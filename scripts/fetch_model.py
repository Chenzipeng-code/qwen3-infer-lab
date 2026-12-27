"""下载 Qwen3-0.6B 权重与分词器。

国内网络可先设置镜像：
    $env:HF_ENDPOINT = "https://hf-mirror.com"
用法：
    python scripts/fetch_model.py --cache D:\hf-cache
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="Qwen/Qwen3-0.6B", help="HuggingFace 仓库名")
    ap.add_argument(
        "--cache",
        default=os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")),
        help="缓存目录",
    )
    args = ap.parse_args()

    from huggingface_hub import snapshot_download

    path = snapshot_download(
        args.repo,
        cache_dir=args.cache,
        allow_patterns=["*.json", "*.safetensors", "*.txt"],
    )
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
