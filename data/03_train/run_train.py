#!/usr/bin/env python3
"""训练入口包装：先打 chunked-CE 补丁，再走 LLaMA-Factory 原生 CLI。

用法与 llamafactory-cli 完全一致：
    python run_train.py train /data/goldthread/03_train/train_sft.yaml
    python run_train.py export --model_name_or_path ...   # 导出不需要补丁，但无副作用
"""
import sys

import chunked_ce_patch  # noqa: F401  (import 时自动 apply)

from llamafactory.cli import main

if __name__ == "__main__":
    main()