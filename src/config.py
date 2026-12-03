"""项目级路径解析。

数据根目录优先级：
1. 环境变量 DATA_ROOT
2. 服务器：/HUBU-AI027/data（账号根目录，数据盘空间大）
3. 其他环境：~/data

本地 Windows 上 ~/data（C:\\Users\\26645\\data）已链接到 D:\\data。
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SERVER_DATA_ROOT = Path("/HUBU-AI027/data")


def _default_data_root() -> Path:
    env = os.environ.get("DATA_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    if os.name != "nt" and SERVER_DATA_ROOT.parent.is_dir():
        return SERVER_DATA_ROOT
    return Path.home() / "data"


DATA_ROOT = _default_data_root()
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
