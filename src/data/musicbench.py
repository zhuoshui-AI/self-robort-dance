"""MusicBench 标注读取与 PyTorch Dataset。

标注字段（官方）：
    location, main_caption, alt_caption, prompt_bpm, prompt_bt, prompt_ch,
    prompt_key, beats, bpm, chords
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from ..config import AUDIO_DIR, SPLIT_FILES, split_path
from .audio import load_audio, log_mel_spectrogram


def load_annotations(path: str | Path) -> list[dict]:
    """读取标注 JSON（官方文件为逐行 JSON Lines），兼容数组/列式等其他格式。"""
    path = Path(path)
    # 官方标注是 JSON Lines：每行一个 JSON 对象
    try:
        df = pd.read_json(path, lines=True)
        if len(df):
            return df.to_dict("records")
    except ValueError:
        pass

    try:
        df = pd.read_json(path)
        if len(df):
            return df.to_dict("records")
    except ValueError:
        pass

    obj = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        for key in ("data", "records", "annotations"):
            if isinstance(obj.get(key), list):
                return obj[key]
        # 列式存储：{"beats": [...], "bpm": [...]}
        if obj and all(isinstance(v, list) for v in obj.values()):
            return [dict(zip(obj.keys(), row)) for row in zip(*obj.values())]
    raise ValueError(f"无法解析标注文件：{path}")


def to_scalar(value, default: float = 0.0) -> float:
    try:
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
        return float(arr[0]) if arr.size else default
    except (TypeError, ValueError):
        return default


def to_float_array(value) -> np.ndarray:
    """把 beats 等字段统一成 float32 一维数组（兼容 [{"time": t}, ...]）。"""
    if value is None:
        return np.zeros(0, dtype=np.float32)
    if isinstance(value, (list, tuple)) and value and isinstance(value[0], dict):
        value = [v.get("time", v.get("timestamp", 0.0)) for v in value]
    try:
        return np.asarray(value, dtype=np.float32).reshape(-1)
    except (TypeError, ValueError):
        return np.zeros(0, dtype=np.float32)


def record_beats(record: dict) -> np.ndarray:
    """节拍时间（秒），升序。

    官方格式为 [beat_times, beat_positions]；也兼容直接给一维时间列表。
    """
    value = record.get("beats")
    if (
        isinstance(value, (list, tuple))
        and len(value) == 2
        and all(isinstance(v, (list, tuple)) for v in value)
    ):
        value = value[0]  # 取拍点时间，丢弃 [1,2,3,4] 拍位
    return np.sort(to_float_array(value))


def record_bpm(record: dict) -> float:
    return to_scalar(record.get("bpm"), 0.0)


class AudioIndex:
    """把 location（如 "musicbench/xxx.wav"）解析为本地音频路径。"""

    def __init__(self, audio_root: str | Path = AUDIO_DIR):
        self.root = Path(audio_root)
        self._by_name: dict[str, Path] | None = None

    def resolve(self, location) -> Path | None:
        if location is None:
            return None
        rel = Path(str(location))
        direct = self.root / rel
        if direct.is_file():
            return direct
        if self._by_name is None:
            self._by_name = {p.name: p for p in self.root.rglob("*.wav")} if self.root.is_dir() else {}
        return self._by_name.get(rel.name)


class MusicBenchDataset(Dataset):
    """返回 log-Mel 频谱与节奏标签。

    每个样本：{"mel": [n_mels, T], "bpm": scalar, "beats": [n_beats],
              "caption": str, "audio_path": str}
    """

    def __init__(
        self,
        split: str = "train",
        data_root: str | Path | None = None,
        audio_root: str | Path | None = None,
        sample_rate: int = 22050,
        n_fft: int = 2048,
        hop_length: int = 512,
        n_mels: int = 128,
        max_seconds: float | None = None,
        require_audio: bool = True,
        subset: int | None = None,
    ):
        json_path = split_path(split) if data_root is None else Path(data_root) / SPLIT_FILES[split]
        if not json_path.is_file():
            raise FileNotFoundError(f"标注文件不存在：{json_path}，请先运行 scripts/download_musicbench.py")

        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.max_seconds = max_seconds
        self.index = AudioIndex(audio_root if audio_root is not None else AUDIO_DIR)

        records = load_annotations(json_path)
        if require_audio:
            records = [r for r in records if self.index.resolve(r.get("location")) is not None]
        if subset is not None:
            records = records[:subset]
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        audio_path = self.index.resolve(rec.get("location"))
        if audio_path is None:
            raise FileNotFoundError(f"找不到音频：{rec.get('location')}")

        wav = load_audio(audio_path, sample_rate=self.sample_rate)
        if self.max_seconds is not None:
            wav = wav[: int(self.max_seconds * self.sample_rate)]
        mel = log_mel_spectrogram(
            wav,
            sample_rate=self.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
        )
        return {
            "mel": mel,
            "bpm": torch.tensor(record_bpm(rec), dtype=torch.float32),
            "beats": torch.from_numpy(record_beats(rec)),
            "caption": str(rec.get("main_caption", "")),
            "audio_path": str(audio_path),
        }


def load_beat_sequences(
    split: str = "train",
    limit: int | None = None,
    min_beats: int = 8,
    data_root: str | Path | None = None,
) -> list[np.ndarray]:
    """读取若干条节拍序列，供强化学习环境按音乐节拍驱动。"""
    json_path = split_path(split) if data_root is None else Path(data_root) / SPLIT_FILES[split]
    if not json_path.is_file():
        return []
    sequences: list[np.ndarray] = []
    for rec in load_annotations(json_path):
        beats = record_beats(rec)
        if beats.size >= min_beats:
            sequences.append(beats)
            if limit is not None and len(sequences) >= limit:
                break
    return sequences
