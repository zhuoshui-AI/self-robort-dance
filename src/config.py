"""项目级路径解析。

数据默认放在 ~/data/MusicBench（Windows 上 ~/data 已链接到 D:\\data），
可用环境变量 DATA_ROOT 覆盖，例如 GPU 服务器上：
    set DATA_ROOT=/data
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_ROOT = Path(os.environ.get("DATA_ROOT", Path.home() / "data")).expanduser().resolve()
MUSICBENCH_DIR = DATA_ROOT / "MusicBench"
AUDIO_DIR = MUSICBENCH_DIR / "audio"

SPLIT_FILES = {
    "train": "MusicBench_train.json",
    "test_A": "MusicBench_test_A.json",
    "test_B": "MusicBench_test_B.json",
}

# Hugging Face 数据集仓库 id（huggingface.co 直连不通，脚本默认走 hf-mirror）
REPO_ID = "amaai-lab/MusicBench"


def split_path(split: str) -> Path:
    """返回某个 split 的标注 JSON 路径。"""
    if split not in SPLIT_FILES:
        raise KeyError(f"未知 split: {split}，可选: {list(SPLIT_FILES)}")
    return MUSICBENCH_DIR / SPLIT_FILES[split]
